import ast
import builtins
import re
import time
from dataclasses import dataclass, field
from typing import Any

from auto_harness_with_tools import parse_libs_field
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset(
    {
        "__annotations__",
        "__builtins__",
        "__class__",
        "__doc__",
        "__file__",
        "__name__",
        "__package__",
        "__spec__",
    }
)

_STARTER_CUE_RE = re.compile(
    r"(?:starting with|starter code|code template|complete the following|"
    r"implement the following|begin with|function signature)\s*:?\s*$",
    flags=re.IGNORECASE,
)

_TRY_NODES = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)


@dataclass
class FunctionContract:
    name: str
    is_async: bool
    posonlyargs: list[str]
    args: list[str]
    kwonlyargs: list[str]
    vararg: str | None
    kwarg: str | None
    pos_defaults: dict[str, ast.expr]
    kw_defaults: dict[str, ast.expr]
    raw_header: str


@dataclass
class ClassContract:
    name: str
    methods: dict[str, FunctionContract] = field(default_factory=dict)


@dataclass
class StarterContract:
    functions: dict[str, FunctionContract] = field(default_factory=dict)
    classes: dict[str, ClassContract] = field(default_factory=dict)
    constants: dict[str, ast.expr] = field(default_factory=dict)
    starter_code: str = ""

    @property
    def entry_point_names(self) -> set[str]:
        return set(self.functions.keys()) | set(self.classes.keys())


@dataclass
class StaticViolation:
    severity: int  # 3=syntax/empty, 2=contract/runtime-error, 1=structural
    message: str


def _parse_starter_ast(block: str) -> ast.Module | None:
    """Parse a potentially incomplete starter code block into an AST."""
    stripped = block.strip("\n")
    if not stripped.strip():
        return None

    candidates = [stripped]
    non_empty_lines = [line for line in stripped.splitlines() if line.strip()]
    code_lines = [
        line for line in non_empty_lines if not line.lstrip().startswith("#")
    ]
    ref_line = code_lines[-1] if code_lines else non_empty_lines[-1]
    indent = len(ref_line) - len(ref_line.lstrip(" "))

    candidates.append(f"{stripped.rstrip()}\n{' ' * (indent + 4)}pass\n")
    if indent > 0:
        candidates.append(f"{stripped.rstrip()}\n{' ' * indent}pass\n")
    candidates.append(f"{stripped.rstrip()}\n    pass\n")

    for candidate in candidates:
        try:
            return ast.parse(candidate)
        except SyntaxError:
            continue
    return None


def _build_function_contract(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> FunctionContract:
    args_node = node.args
    posonly = [a.arg for a in args_node.posonlyargs]
    regular = [a.arg for a in args_node.args]
    kwonly = [a.arg for a in args_node.kwonlyargs]
    all_pos = posonly + regular

    pos_defaults: dict[str, ast.expr] = {}
    if args_node.defaults:
        default_params = all_pos[len(all_pos) - len(args_node.defaults) :]
        for param_name, default_expr in zip(default_params, args_node.defaults):
            pos_defaults[param_name] = default_expr

    kw_defaults: dict[str, ast.expr] = {}
    for param_name, default_expr in zip(kwonly, args_node.kw_defaults):
        if default_expr is not None:
            kw_defaults[param_name] = default_expr

    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    try:
        header = f"{prefix} {node.name}({ast.unparse(args_node)}):"
    except Exception:
        header = f"{prefix} {node.name}(...):"

    return FunctionContract(
        name=node.name,
        is_async=isinstance(node, ast.AsyncFunctionDef),
        posonlyargs=posonly,
        args=regular,
        kwonlyargs=kwonly,
        vararg=args_node.vararg.arg if args_node.vararg else None,
        kwarg=args_node.kwarg.arg if args_node.kwarg else None,
        pos_defaults=pos_defaults,
        kw_defaults=kw_defaults,
        raw_header=header,
    )


def _extract_module_constants(tree: ast.Module) -> dict[str, ast.expr]:
    """Extract top-level simple Name assignments as module constants."""
    constants: dict[str, ast.expr] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                constants[stmt.target.id] = stmt.value
    return constants


def _extract_starter_contract(instruction_prompt: str) -> StarterContract:
    """Extract required entry points, signatures, and constants from the prompt."""
    matches = list(
        re.finditer(
            r"```(?:python|py)?[ \t]*\n(.*?)```",
            instruction_prompt,
            flags=re.DOTALL | re.IGNORECASE,
        )
    )
    if not matches:
        return StarterContract()

    parsed_candidates: list[tuple[bool, str, ast.Module]] = []
    for match in matches:
        block = match.group(1)
        tree = _parse_starter_ast(block)
        if tree is None:
            continue
        has_entry = any(
            isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            )
            for stmt in tree.body
        )
        if not has_entry:
            continue
        prefix_text = instruction_prompt[max(0, match.start() - 160) : match.start()]
        is_cued = bool(_STARTER_CUE_RE.search(prefix_text.strip()))
        parsed_candidates.append((is_cued, block.strip(), tree))

    if not parsed_candidates:
        return StarterContract()

    cued = [item for item in parsed_candidates if item[0]]
    _, starter_block, tree = cued[-1] if cued else parsed_candidates[-1]

    contract = StarterContract(
        constants=_extract_module_constants(tree),
        starter_code=starter_block,
    )
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            contract.functions[stmt.name] = _build_function_contract(stmt)
        elif isinstance(stmt, ast.ClassDef):
            methods: dict[str, FunctionContract] = {}
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods[item.name] = _build_function_contract(item)
            contract.classes[stmt.name] = ClassContract(
                name=stmt.name, methods=methods
            )
    return contract


def _extract_solution(text: str, expected_names: set[str] | None = None) -> str:
    """Extract the most complete Python solution block from model output."""
    if not text:
        return ""
    blocks = re.findall(
        r"```(?:python|py)?[ \t]*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if len(blocks) <= 1:
        return extract_python_code(text).strip()

    expected = expected_names or set()
    matching_entry_blocks: list[str] = []
    valid_def_blocks: list[str] = []
    valid_blocks: list[str] = []
    non_empty_blocks: list[str] = []

    for block in blocks:
        code = block.strip()
        if not code:
            continue
        non_empty_blocks.append(code)
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        valid_blocks.append(code)
        top_entries = {
            stmt.name
            for stmt in tree.body
            if isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            )
        }
        if top_entries:
            valid_def_blocks.append(code)
            if expected and (top_entries & expected):
                matching_entry_blocks.append(code)

    if matching_entry_blocks:
        return max(matching_entry_blocks, key=len)
    if valid_def_blocks:
        return max(valid_def_blocks, key=len)
    if valid_blocks:
        return max(valid_blocks, key=len)
    if non_empty_blocks:
        return max(non_empty_blocks, key=len)
    return extract_python_code(text).strip()


def _strict_literal_equal(a: Any, b: Any) -> bool:
    """Compare Python literals while distinguishing bool from int."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(
            _strict_literal_equal(x, y) for x, y in zip(a, b)
        )
    if isinstance(a, dict):
        return (
            len(a) == len(b)
            and set(a.keys()) == set(b.keys())
            and all(_strict_literal_equal(a[k], b[k]) for k in a)
        )
    if isinstance(a, set):
        return a == b
    return a == b


def _callable_tail_name(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def _defaults_equivalent(
    expected: ast.expr,
    actual: ast.expr,
    starter_consts: dict[str, ast.expr],
    actual_consts: dict[str, ast.expr],
) -> bool:
    """Determine if two default-argument AST expressions are equivalent."""
    try:
        exp_src = ast.unparse(expected)
        act_src = ast.unparse(actual)
    except Exception:
        return True

    if exp_src == act_src:
        return True

    exp_res = (
        starter_consts.get(expected.id, expected)
        if isinstance(expected, ast.Name)
        else expected
    )
    act_res = (
        actual_consts.get(actual.id, actual)
        if isinstance(actual, ast.Name)
        else actual
    )
    try:
        if ast.unparse(exp_res) == ast.unparse(act_res):
            return True
    except Exception:
        pass

    try:
        exp_val = ast.literal_eval(exp_res)
        act_val = ast.literal_eval(act_res)
        return _strict_literal_equal(exp_val, act_val)
    except Exception:
        pass

    if isinstance(exp_res, ast.Call) and isinstance(act_res, ast.Call):
        exp_tail = _callable_tail_name(exp_res.func)
        act_tail = _callable_tail_name(act_res.func)
        if exp_tail and exp_tail == act_tail:
            try:
                exp_args = [ast.unparse(a) for a in exp_res.args]
                act_args = [ast.unparse(a) for a in act_res.args]
                exp_kw = {
                    kw.arg: ast.unparse(kw.value) for kw in exp_res.keywords
                }
                act_kw = {
                    kw.arg: ast.unparse(kw.value) for kw in act_res.keywords
                }
                if exp_args == act_args and exp_kw == act_kw:
                    return True
            except Exception:
                pass

    return False


def _compare_function_signature(
    expected: FunctionContract,
    actual_node: ast.FunctionDef | ast.AsyncFunctionDef,
    starter_consts: dict[str, ast.expr],
    actual_consts: dict[str, ast.expr],
    qualname: str,
) -> list[StaticViolation]:
    """Compare an actual function AST node against its required contract."""
    actual = _build_function_contract(actual_node)
    violations: list[StaticViolation] = []

    if expected.is_async != actual.is_async:
        exp_kind = "async def" if expected.is_async else "def"
        act_kind = "async def" if actual.is_async else "def"
        violations.append(
            StaticViolation(
                2,
                f"Function '{qualname}' must be '{exp_kind}', got '{act_kind}'.",
            )
        )

    for field_name in ("posonlyargs", "args", "kwonlyargs", "vararg", "kwarg"):
        exp_val = getattr(expected, field_name)
        act_val = getattr(actual, field_name)
        if exp_val != act_val:
            violations.append(
                StaticViolation(
                    2,
                    f"Signature mismatch for '{qualname}' ({field_name}): "
                    f"expected {exp_val!r}, got {act_val!r} "
                    f"(required header: `{expected.raw_header}`).",
                )
            )

    # Check positional default presence and values
    if set(expected.pos_defaults.keys()) != set(actual.pos_defaults.keys()):
        missing = sorted(
            set(expected.pos_defaults.keys()) - set(actual.pos_defaults.keys())
        )
        extra = sorted(
            set(actual.pos_defaults.keys()) - set(expected.pos_defaults.keys())
        )
        if missing:
            violations.append(
                StaticViolation(
                    2,
                    f"Missing default argument(s) in '{qualname}' for parameter(s) "
                    f"{missing} (required header: `{expected.raw_header}`).",
                )
            )
        if extra:
            violations.append(
                StaticViolation(
                    2,
                    f"Unexpected default argument(s) added in '{qualname}' for parameter(s) "
                    f"{extra} (required header: `{expected.raw_header}`).",
                )
            )

    for param, exp_expr in expected.pos_defaults.items():
        if param in actual.pos_defaults:
            act_expr = actual.pos_defaults[param]
            if not _defaults_equivalent(
                exp_expr, act_expr, starter_consts, actual_consts
            ):
                violations.append(
                    StaticViolation(
                        2,
                        f"Default value mismatch for parameter '{param}' in '{qualname}': "
                        f"expected `{ast.unparse(exp_expr)}`, got `{ast.unparse(act_expr)}`.",
                    )
                )

    # Check keyword-only default presence and values
    if set(expected.kw_defaults.keys()) != set(actual.kw_defaults.keys()):
        missing_kw = sorted(
            set(expected.kw_defaults.keys()) - set(actual.kw_defaults.keys())
        )
        extra_kw = sorted(
            set(actual.kw_defaults.keys()) - set(expected.kw_defaults.keys())
        )
        if missing_kw:
            violations.append(
                StaticViolation(
                    2,
                    f"Missing keyword-only default(s) in '{qualname}' for {missing_kw}.",
                )
            )
        if extra_kw:
            violations.append(
                StaticViolation(
                    2,
                    f"Unexpected keyword-only default(s) in '{qualname}' for {extra_kw}.",
                )
            )

    for param, exp_expr in expected.kw_defaults.items():
        if param in actual.kw_defaults:
            act_expr = actual.kw_defaults[param]
            if not _defaults_equivalent(
                exp_expr, act_expr, starter_consts, actual_consts
            ):
                violations.append(
                    StaticViolation(
                        2,
                        f"Default value mismatch for keyword-only parameter '{param}' "
                        f"in '{qualname}': expected `{ast.unparse(exp_expr)}`, "
                        f"got `{ast.unparse(act_expr)}`.",
                    )
                )

    return violations


def _is_stub_body(body: list[ast.stmt]) -> bool:
    """Return True if a function body is only docstring / pass / Ellipsis / NotImplementedError."""
    meaningful: list[ast.stmt] = []
    for idx, stmt in enumerate(body):
        if (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        if isinstance(stmt, ast.Pass):
            continue
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is Ellipsis
        ):
            continue
        meaningful.append(stmt)

    if not meaningful:
        return True

    if len(meaningful) == 1 and isinstance(meaningful[0], ast.Raise):
        exc = meaningful[0].exc
        if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
            return True
        if (
            isinstance(exc, ast.Call)
            and isinstance(exc.func, ast.Name)
            and exc.func.id == "NotImplementedError"
        ):
            return True
    return False


def _extract_target_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            names.add(sub.id)
    return names


def _extract_pattern_names(pattern: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(pattern):
        if hasattr(ast, "MatchAs") and isinstance(sub, ast.MatchAs):
            if sub.name:
                names.add(sub.name)
        elif hasattr(ast, "MatchStar") and isinstance(sub, ast.MatchStar):
            if sub.name:
                names.add(sub.name)
        elif hasattr(ast, "MatchMapping") and isinstance(sub, ast.MatchMapping):
            if sub.rest:
                names.add(sub.rest)
    return names


def _collect_scope_bindings(
    stmts: list[ast.stmt],
    global_assigned: set[str] | None = None,
) -> tuple[set[str], bool]:
    """Collect names bound directly in the current lexical scope (pass 1).

    Returns (bound_names, has_star_import).
    """
    bound: set[str] = set()
    has_star = False
    declared_globals: set[str] = set()

    def _collect_walrus(expr: ast.AST) -> None:
        if isinstance(
            expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            return
        if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name):
            bound.add(expr.target.id)
        for child in ast.iter_child_nodes(expr):
            _collect_walrus(child)

    def _visit_stmt(stmt: ast.stmt) -> None:
        nonlocal has_star
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name == "*":
                    has_star = True
                else:
                    bound.add(alias.asname or alias.name)
        elif isinstance(
            stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            bound.add(stmt.name)
            for dec in stmt.decorator_list:
                _collect_walrus(dec)
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d in stmt.args.defaults:
                    _collect_walrus(d)
                for d in stmt.args.kw_defaults:
                    if d is not None:
                        _collect_walrus(d)
            else:
                for b in stmt.bases:
                    _collect_walrus(b)
                for kw in stmt.keywords:
                    _collect_walrus(kw.value)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                bound.update(_extract_target_names(target))
            _collect_walrus(stmt.value)
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                bound.update(_extract_target_names(stmt.target))
                _collect_walrus(stmt.value)
        elif isinstance(stmt, ast.AugAssign):
            bound.update(_extract_target_names(stmt.target))
            _collect_walrus(stmt.value)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            bound.update(_extract_target_names(stmt.target))
            _collect_walrus(stmt.iter)
            for s in stmt.body:
                _visit_stmt(s)
            for s in stmt.orelse:
                _visit_stmt(s)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                _collect_walrus(item.context_expr)
                if item.optional_vars is not None:
                    bound.update(_extract_target_names(item.optional_vars))
            for s in stmt.body:
                _visit_stmt(s)
        elif isinstance(stmt, ast.If):
            _collect_walrus(stmt.test)
            for s in stmt.body:
                _visit_stmt(s)
            for s in stmt.orelse:
                _visit_stmt(s)
        elif isinstance(stmt, ast.While):
            _collect_walrus(stmt.test)
            for s in stmt.body:
                _visit_stmt(s)
            for s in stmt.orelse:
                _visit_stmt(s)
        elif isinstance(stmt, _TRY_NODES):
            for s in stmt.body:
                _visit_stmt(s)
            for handler in stmt.handlers:
                if handler.name:
                    bound.add(handler.name)
                for s in handler.body:
                    _visit_stmt(s)
            for s in stmt.orelse:
                _visit_stmt(s)
            for s in stmt.finalbody:
                _visit_stmt(s)
        elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            _collect_walrus(stmt.subject)
            for case in stmt.cases:
                bound.update(_extract_pattern_names(case.pattern))
                if case.guard is not None:
                    _collect_walrus(case.guard)
                for s in case.body:
                    _visit_stmt(s)
        elif hasattr(ast, "TypeAlias") and isinstance(stmt, ast.TypeAlias):
            if isinstance(stmt.name, ast.Name):
                bound.add(stmt.name.id)
        elif isinstance(stmt, ast.Global):
            declared_globals.update(stmt.names)
        elif isinstance(
            stmt, (ast.Expr, ast.Return, ast.Assert, ast.Raise, ast.Delete)
        ):
            _collect_walrus(stmt)

    for s in stmts:
        _visit_stmt(s)

    if global_assigned is not None and declared_globals:
        global_assigned.update(bound & declared_globals)

    return bound, has_star


def _find_undefined_names(tree: ast.Module) -> list[tuple[int, str]]:
    """Statically detect runtime NameErrors across lexical scopes."""
    # Bail out safely if dynamic namespace mutation or star imports are present.
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(
            a.name == "*" for a in node.names
        ):
            return []
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"exec", "globals", "locals", "vars"}
        ):
            return []

    global_assigned: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _collect_scope_bindings(node.body, global_assigned=global_assigned)

    mod_bindings, has_star = _collect_scope_bindings(tree.body)
    if has_star:
        return []
    mod_bindings |= global_assigned

    errors: list[tuple[int, str]] = []
    seen_errors: set[tuple[int, str]] = set()

    def _record(node: ast.AST, name: str) -> None:
        key = (getattr(node, "lineno", 0), name)
        if key not in seen_errors:
            seen_errors.add(key)
            errors.append(key)

    def _param_names(args: ast.arguments) -> set[str]:
        names = {a.arg for a in args.posonlyargs}
        names |= {a.arg for a in args.args}
        names |= {a.arg for a in args.kwonlyargs}
        if args.vararg:
            names.add(args.vararg.arg)
        if args.kwarg:
            names.add(args.kwarg.arg)
        return names

    def _check_pattern(pattern: ast.AST, visible: set[str]) -> None:
        if hasattr(ast, "MatchClass") and isinstance(pattern, ast.MatchClass):
            _check_expr(pattern.cls, visible)
            for p in pattern.patterns:
                _check_pattern(p, visible)
            for p in pattern.kwd_patterns:
                _check_pattern(p, visible)
        elif hasattr(ast, "MatchValue") and isinstance(pattern, ast.MatchValue):
            _check_expr(pattern.value, visible)
        elif hasattr(ast, "MatchMapping") and isinstance(
            pattern, ast.MatchMapping
        ):
            for k in pattern.keys:
                _check_expr(k, visible)
            for p in pattern.patterns:
                _check_pattern(p, visible)
        elif hasattr(ast, "MatchSequence") and isinstance(
            pattern, ast.MatchSequence
        ):
            for p in pattern.patterns:
                _check_pattern(p, visible)
        elif hasattr(ast, "MatchOr") and isinstance(pattern, ast.MatchOr):
            for p in pattern.patterns:
                _check_pattern(p, visible)
        elif hasattr(ast, "MatchAs") and isinstance(pattern, ast.MatchAs):
            if pattern.pattern is not None:
                _check_pattern(pattern.pattern, visible)

    def _check_comp(
        generators: list[ast.comprehension],
        exprs: list[ast.expr],
        visible: set[str],
    ) -> None:
        comp_visible = set(visible)
        for idx, gen in enumerate(generators):
            _check_expr(gen.iter, visible if idx == 0 else comp_visible)
            comp_visible |= _extract_target_names(gen.target)
            for if_expr in gen.ifs:
                _check_expr(if_expr, comp_visible)
        for expr in exprs:
            _check_expr(expr, comp_visible)

    def _check_expr(expr: ast.AST | None, visible: set[str]) -> None:
        if expr is None:
            return
        if isinstance(expr, ast.Name):
            if isinstance(expr.ctx, ast.Load):
                if expr.id not in visible and expr.id not in _BUILTIN_NAMES:
                    _record(expr, expr.id)
            return
        if isinstance(expr, ast.Lambda):
            for d in expr.args.defaults:
                _check_expr(d, visible)
            for d in expr.args.kw_defaults:
                if d is not None:
                    _check_expr(d, visible)
            lam_visible = visible | _param_names(expr.args)
            _check_expr(expr.body, lam_visible)
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            _check_comp(expr.generators, [expr.elt], visible)
            return
        if isinstance(expr, ast.DictComp):
            _check_comp(expr.generators, [expr.key, expr.value], visible)
            return
        if isinstance(expr, ast.NamedExpr):
            _check_expr(expr.value, visible)
            return
        for child in ast.iter_child_nodes(expr):
            _check_expr(child, visible)

    def _check_stmts(
        stmts: list[ast.stmt],
        visible: set[str],
        enclosing_for_defs: set[str],
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Pass, ast.Break, ast.Continue)):
                continue
            if hasattr(ast, "TypeAlias") and isinstance(stmt, ast.TypeAlias):
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in stmt.decorator_list:
                    _check_expr(dec, visible)
                for d in stmt.args.defaults:
                    _check_expr(d, visible)
                for d in stmt.args.kw_defaults:
                    if d is not None:
                        _check_expr(d, visible)
                local_bound, _ = _collect_scope_bindings(stmt.body)
                func_visible = (
                    enclosing_for_defs | _param_names(stmt.args) | local_bound
                )
                _check_stmts(stmt.body, func_visible, func_visible)
            elif isinstance(stmt, ast.ClassDef):
                for dec in stmt.decorator_list:
                    _check_expr(dec, visible)
                for base in stmt.bases:
                    _check_expr(base, visible)
                for kw in stmt.keywords:
                    _check_expr(kw.value, visible)
                class_bound, _ = _collect_scope_bindings(stmt.body)
                class_visible = visible | class_bound
                # Methods inside a class do NOT inherit class_bound in Python.
                _check_stmts(stmt.body, class_visible, enclosing_for_defs)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    _check_expr(target, visible)
                _check_expr(stmt.value, visible)
            elif isinstance(stmt, ast.AnnAssign):
                # Skip annotation expressions (may be forward references).
                _check_expr(stmt.target, visible)
                _check_expr(stmt.value, visible)
            elif isinstance(stmt, ast.AugAssign):
                # Check target as Load as well since AugAssign reads it first.
                if isinstance(stmt.target, ast.Name):
                    if (
                        stmt.target.id not in visible
                        and stmt.target.id not in _BUILTIN_NAMES
                    ):
                        _record(stmt.target, stmt.target.id)
                else:
                    _check_expr(stmt.target, visible)
                _check_expr(stmt.value, visible)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _check_expr(stmt.target, visible)
                _check_expr(stmt.iter, visible)
                _check_stmts(stmt.body, visible, enclosing_for_defs)
                _check_stmts(stmt.orelse, visible, enclosing_for_defs)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _check_expr(item.context_expr, visible)
                    if item.optional_vars is not None:
                        _check_expr(item.optional_vars, visible)
                _check_stmts(stmt.body, visible, enclosing_for_defs)
            elif isinstance(stmt, ast.If):
                _check_expr(stmt.test, visible)
                _check_stmts(stmt.body, visible, enclosing_for_defs)
                _check_stmts(stmt.orelse, visible, enclosing_for_defs)
            elif isinstance(stmt, ast.While):
                _check_expr(stmt.test, visible)
                _check_stmts(stmt.body, visible, enclosing_for_defs)
                _check_stmts(stmt.orelse, visible, enclosing_for_defs)
            elif isinstance(stmt, _TRY_NODES):
                _check_stmts(stmt.body, visible, enclosing_for_defs)
                for handler in stmt.handlers:
                    _check_expr(handler.type, visible)
                    _check_stmts(handler.body, visible, enclosing_for_defs)
                _check_stmts(stmt.orelse, visible, enclosing_for_defs)
                _check_stmts(stmt.finalbody, visible, enclosing_for_defs)
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                _check_expr(stmt.subject, visible)
                for case in stmt.cases:
                    _check_pattern(case.pattern, visible)
                    _check_expr(case.guard, visible)
                    _check_stmts(case.body, visible, enclosing_for_defs)
            else:
                for child in ast.iter_child_nodes(stmt):
                    _check_expr(child, visible)

    _check_stmts(tree.body, set(mod_bindings), set(mod_bindings))
    return errors


def _find_param_import_shadowing(tree: ast.Module) -> list[StaticViolation]:
    """Detect calling a parameter that shadows a module-level imported callable."""
    imported_names: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                imported_names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name != "*":
                    imported_names.add(alias.asname or alias.name)

    if not imported_names:
        return []

    violations: list[StaticViolation] = []
    for stmt in tree.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        fc = _build_function_contract(stmt)
        all_params = set(fc.posonlyargs) | set(fc.args) | set(fc.kwonlyargs)
        shadowed = all_params & imported_names
        if not shadowed:
            continue

        non_callable_defaults: set[str] = set()
        for pname, dexpr in {**fc.pos_defaults, **fc.kw_defaults}.items():
            try:
                val = ast.literal_eval(dexpr)
                if not callable(val):
                    non_callable_defaults.add(pname)
            except Exception:
                pass

        for sub in ast.walk(stmt):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id in shadowed
            ):
                pname = sub.func.id
                passes_self = any(
                    isinstance(arg, ast.Name) and arg.id == pname
                    for arg in sub.args
                )
                if passes_self or pname in non_callable_defaults:
                    violations.append(
                        StaticViolation(
                            2,
                            f"Line {getattr(sub, 'lineno', '?')}: Calling `{pname}(...)` "
                            f"inside '{stmt.name}' fails because parameter '{pname}' shadows "
                            f"the imported symbol '{pname}'. Alias the import or import the "
                            f"parent module instead of renaming the parameter.",
                        )
                    )
                    break
    return violations


def _is_main_guard(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.If):
        return False
    test = stmt.test
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
    ):
        left, right = test.left, test.comparators[0]
        is_name_left = (
            isinstance(left, ast.Name)
            and left.id == "__name__"
            and isinstance(right, ast.Constant)
            and right.value == "__main__"
        )
        is_name_right = (
            isinstance(right, ast.Name)
            and right.id == "__name__"
            and isinstance(left, ast.Constant)
            and left.value == "__main__"
        )
        return is_name_left or is_name_right
    return False


def _find_top_level_entry_calls(
    tree: ast.Module, entry_names: set[str]
) -> list[StaticViolation]:
    """Detect unguarded top-level calls to required entry point functions."""
    if not entry_names:
        return []
    violations: list[StaticViolation] = []
    for stmt in tree.body:
        if isinstance(
            stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ) or _is_main_guard(stmt):
            continue
        for sub in ast.walk(stmt):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id in entry_names
            ):
                violations.append(
                    StaticViolation(
                        1,
                        f"Line {getattr(sub, 'lineno', '?')}: Unguarded top-level call to "
                        f"'{sub.func.id}(...)'. Remove example/test invocations at module top level.",
                    )
                )
                break
    return violations


def analyze_code_ast(
    code: str, contract: StarterContract
) -> tuple[int, list[str]]:
    """Run deterministic AST static analysis on generated Python code.

    Returns (max_severity, violation_messages).
    Severity: 0=clean, 1=structural, 2=contract/runtime-error, 3=syntax/empty.
    """
    if not code or not code.strip():
        return 3, ["Generated solution is empty."]

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return 3, [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    try:
        compile(tree, "<solution>", "exec")
    except SyntaxError as exc:
        return 3, [f"Compile-time SyntaxError at line {exc.lineno}: {exc.msg}"]

    violations: list[StaticViolation] = []
    actual_consts = _extract_module_constants(tree)

    # Track final top-level binding for each name so overwritten definitions are caught.
    final_top_defs: dict[str, ast.stmt] = {}
    for stmt in tree.body:
        if isinstance(
            stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            final_top_defs[stmt.name] = stmt
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    final_top_defs[target.id] = stmt
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                final_top_defs[stmt.target.id] = stmt

    # 1. Verify required top-level functions, signatures, defaults, and non-stub bodies.
    for func_name, expected_func in contract.functions.items():
        node = final_top_defs.get(func_name)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            violations.append(
                StaticViolation(
                    2,
                    f"Missing required top-level function '{func_name}' "
                    f"(required header: `{expected_func.raw_header}`).",
                )
            )
            continue

        violations.extend(
            _compare_function_signature(
                expected_func,
                node,
                contract.constants,
                actual_consts,
                func_name,
            )
        )
        if _is_stub_body(node.body):
            violations.append(
                StaticViolation(
                    2,
                    f"Function '{func_name}' has an empty or placeholder stub body.",
                )
            )

    # 2. Verify required top-level classes and their required methods.
    for cls_name, expected_cls in contract.classes.items():
        node = final_top_defs.get(cls_name)
        if not isinstance(node, ast.ClassDef):
            violations.append(
                StaticViolation(
                    2, f"Missing required top-level class '{cls_name}'."
                )
            )
            continue

        actual_methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                actual_methods[item.name] = item

        for method_name, expected_method in expected_cls.methods.items():
            mnode = actual_methods.get(method_name)
            if mnode is None:
                violations.append(
                    StaticViolation(
                        2,
                        f"Missing required method '{cls_name}.{method_name}' "
                        f"(required header: `{expected_method.raw_header}`).",
                    )
                )
                continue
            violations.extend(
                _compare_function_signature(
                    expected_method,
                    mnode,
                    contract.constants,
                    actual_consts,
                    f"{cls_name}.{method_name}",
                )
            )
            if _is_stub_body(mnode.body):
                violations.append(
                    StaticViolation(
                        2,
                        f"Method '{cls_name}.{method_name}' has an empty or placeholder stub body.",
                    )
                )

    # 3. Verify required starter module-level constants.
    for const_name, expected_expr in contract.constants.items():
        if const_name not in actual_consts:
            violations.append(
                StaticViolation(
                    1,
                    f"Missing starter module-level constant '{const_name}' "
                    f"(starter defines `{const_name} = {ast.unparse(expected_expr)}`).",
                )
            )
            continue
        actual_expr = actual_consts[const_name]
        try:
            exp_lit = ast.literal_eval(expected_expr)
            act_lit = ast.literal_eval(actual_expr)
            if not _strict_literal_equal(exp_lit, act_lit):
                violations.append(
                    StaticViolation(
                        1,
                        f"Starter module-level constant '{const_name}' was modified: "
                        f"expected `{ast.unparse(expected_expr)}`, "
                        f"got `{ast.unparse(actual_expr)}`.",
                    )
                )
        except Exception:
            pass

    # 4. Detect undefined runtime names across lexical scopes.
    undefined = _find_undefined_names(tree)
    for lineno, name in undefined[:8]:
        violations.append(
            StaticViolation(
                2,
                f"Line {lineno}: Name '{name}' is used without being imported or defined.",
            )
        )

    # 5. Detect parameter shadowing of imported callables (e.g., `seed(seed)`).
    violations.extend(_find_param_import_shadowing(tree))

    # 6. Detect unguarded top-level calls to required entry points.
    violations.extend(
        _find_top_level_entry_calls(tree, set(contract.functions.keys()))
    )

    if not violations:
        return 0, []

    max_severity = max(v.severity for v in violations)
    return max_severity, [v.message for v in violations]


class ASTStaticVerificationHarness(AgenticHarness):
    """One-shot generation guarded by deterministic AST static verification."""

    MAX_CALLS = 3

    def _build_initial_prompt(self, row: DataSetRow) -> str:
        _ = parse_libs_field(row.libs)
        return (
            f"{row.instruction_prompt.strip()}\n\n"
            "Before coding, briefly consider the exact input/output contract, starter imports "
            "and constants, and edge cases (including empty or degenerate inputs). Preserve the "
            "exact starter function signature, parameter names, default values, and module-level "
            "constants. Keep the solution direct and faithful to the specification without adding "
            "unrequested parameters, behavior, or extra exceptions, and provide the complete "
            "self-contained code in a single ```python ... ``` block."
        )

    def _build_repair_prompt(
        self,
        row: DataSetRow,
        contract: StarterContract,
        previous_code: str,
        violations: list[str],
    ) -> str:
        violation_lines = "\n".join(f"- {v}" for v in violations)
        starter_section = (
            f"Required Starter Context:\n```python\n{contract.starter_code}\n```\n\n"
            if contract.starter_code
            else ""
        )
        return (
            "The Python solution below failed deterministic AST static analysis checks. "
            "Make the minimal targeted fix needed to resolve ONLY the listed violations "
            "while preserving the rest of the implementation.\n\n"
            f"Static Analysis Violations:\n{violation_lines}\n\n"
            f"{starter_section}"
            f"Problem Specification:\n{row.instruction_prompt.strip()}\n\n"
            f"Previous Solution:\n```python\n{previous_code}\n```\n\n"
            "Return ONLY one complete, corrected, self-contained ```python ... ``` block."
        )

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="ASTStaticVerificationHarness",
        )

        contract = _extract_starter_contract(row.instruction_prompt)
        expected_names = contract.entry_point_names

        # Call 1: Clean, direct initial solution generation.
        raw = client.generate(
            self._build_initial_prompt(row),
            usage=trace.usage,
            max_output_tokens=8192,
        )
        calls_used = 1
        best_code = _extract_solution(raw, expected_names)
        best_severity, best_violations = analyze_code_ast(best_code, contract)

        # Repair ONLY when concrete AST static violations are detected.
        while best_severity > 0 and calls_used < self.MAX_CALLS:
            trace.error_history.extend(best_violations)
            repair_prompt = self._build_repair_prompt(
                row, contract, best_code, best_violations
            )
            repaired_raw = client.generate(
                repair_prompt,
                usage=trace.usage,
                max_output_tokens=8192,
            )
            calls_used += 1
            if not repaired_raw or not repaired_raw.strip():
                break

            repaired_code = _extract_solution(repaired_raw, expected_names)
            rep_severity, rep_violations = analyze_code_ast(
                repaired_code, contract
            )

            # Accept repaired code only if it strictly reduces static defects.
            if repaired_code and (rep_severity, len(rep_violations)) < (
                best_severity,
                len(best_violations),
            ):
                best_code = repaired_code
                best_severity = rep_severity
                best_violations = rep_violations
            else:
                if rep_violations:
                    trace.error_history.extend(rep_violations)
                break

        if best_severity > 0 and best_violations:
            if not trace.error_history or trace.error_history[-len(best_violations) :] != best_violations:
                trace.error_history.extend(best_violations)

        trace.final_solution = best_code
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace