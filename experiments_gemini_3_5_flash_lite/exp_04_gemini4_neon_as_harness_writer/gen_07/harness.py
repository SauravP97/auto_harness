import ast
import builtins
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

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

_VR_MARKER_RE = re.compile(r"<<<VR>>>(.*?)<<<ENDVR>>>", flags=re.DOTALL)

_OBJECTIVE_SOLUTION_EXCS: frozenset[str] = frozenset(
    {
        "NameError",
        "UnboundLocalError",
        "ZeroDivisionError",
        "RecursionError",
        "SyntaxError",
        "IndentationError",
    }
)

_OBJECTIVE_LIBRARY_EXCS: frozenset[str] = frozenset(
    {
        "TypeError",
        "AttributeError",
        "RuntimeError",
        "KeyError",
        "IndexError",
        "NotImplementedError",
        "LookupError",
    }
)

_NETWORK_OR_OS_EXCS: frozenset[str] = frozenset(
    {
        "ConnectionError",
        "TimeoutError",
        "URLError",
        "HTTPError",
        "OSError",
        "PermissionError",
        "FileNotFoundError",
        "RequestException",
        "SSLError",
        "ConnectTimeout",
        "ReadTimeout",
        "gaierror",
    }
)

_TRY_NODES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


@dataclass
class FunctionContract:
    name: str
    is_async: bool
    posonlyargs: list[str]
    args: list[str]
    kwonlyargs: list[str]
    vararg: str | None
    kwarg: str | None
    pos_default_params: set[str]
    kw_default_params: set[str]
    raw_header: str


@dataclass
class ClassContract:
    name: str
    methods: dict[str, FunctionContract] = field(default_factory=dict)


@dataclass
class StarterContract:
    functions: dict[str, FunctionContract] = field(default_factory=dict)
    classes: dict[str, ClassContract] = field(default_factory=dict)
    constants: set[str] = field(default_factory=set)
    starter_code: str = ""

    @property
    def entry_names(self) -> set[str]:
        return set(self.functions.keys()) | set(self.classes.keys())


@dataclass
class VerifyResult:
    status: str  # all_passed | failures_found | solution_load_error | test_load_error | no_tests | infra_failure | invalid_verification
    passed: list[str] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)
    infra: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""

    @property
    def failed_names(self) -> set[str]:
        return {str(item.get("name", "")) for item in self.failed if item.get("name")}


def _parse_starter_ast(block: str) -> ast.Module | None:
    stripped = block.strip("\n")
    if not stripped.strip():
        return None

    non_empty = [ln for ln in stripped.splitlines() if ln.strip()]
    code_lines = [ln for ln in non_empty if not ln.lstrip().startswith("#")]
    ref_line = code_lines[-1] if code_lines else non_empty[-1]
    indent = len(ref_line) - len(ref_line.lstrip(" "))

    candidates = [
        stripped,
        f"{stripped.rstrip()}\n{' ' * (indent + 4)}pass\n",
        f"{stripped.rstrip()}\n    pass\n",
    ]
    if indent > 0:
        candidates.append(f"{stripped.rstrip()}\n{' ' * indent}pass\n")

    for cand in candidates:
        try:
            return ast.parse(cand)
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

    pos_default_params: set[str] = set()
    if args_node.defaults:
        pos_default_params = set(all_pos[len(all_pos) - len(args_node.defaults) :])

    kw_default_params = {
        p for p, d in zip(kwonly, args_node.kw_defaults) if d is not None
    }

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
        pos_default_params=pos_default_params,
        kw_default_params=kw_default_params,
        raw_header=header,
    )


def _extract_starter_contract(instruction_prompt: str) -> StarterContract:
    matches = list(
        re.finditer(
            r"```(?:python|py)?[ \t]*\n(.*?)```",
            instruction_prompt,
            flags=re.DOTALL | re.IGNORECASE,
        )
    )
    if not matches:
        return StarterContract()

    candidates: list[tuple[bool, str, ast.Module]] = []
    for match in matches:
        block = match.group(1)
        tree = _parse_starter_ast(block)
        if tree is None:
            continue
        has_entry = any(
            isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            for stmt in tree.body
        )
        if not has_entry:
            continue
        prefix_text = instruction_prompt[max(0, match.start() - 160) : match.start()]
        is_cued = bool(_STARTER_CUE_RE.search(prefix_text.strip()))
        candidates.append((is_cued, block.strip(), tree))

    if not candidates:
        return StarterContract()

    cued = [c for c in candidates if c[0]]
    _, starter_block, tree = cued[-1] if cued else candidates[-1]

    contract = StarterContract(starter_code=starter_block)
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    contract.constants.add(target.id)
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                contract.constants.add(stmt.target.id)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            contract.functions[stmt.name] = _build_function_contract(stmt)
        elif isinstance(stmt, ast.ClassDef):
            methods = {
                item.name: _build_function_contract(item)
                for item in stmt.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            contract.classes[stmt.name] = ClassContract(name=stmt.name, methods=methods)
    return contract


def _extract_solution(text: str, expected_names: set[str] | None = None) -> str:
    if not text or not text.strip():
        return ""
    blocks = re.findall(
        r"```(?:python|py)?[ \t]*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if len(blocks) <= 1:
        return extract_python_code(text).strip()

    expected = expected_names or set()
    matching_blocks: list[str] = []
    def_blocks: list[str] = []
    valid_blocks: list[str] = []

    for block in blocks:
        code = block.strip()
        if not code:
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        valid_blocks.append(code)
        top_entries = {
            stmt.name
            for stmt in tree.body
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        if top_entries:
            def_blocks.append(code)
            if expected and (top_entries & expected):
                matching_blocks.append(code)

    if matching_blocks:
        return max(matching_blocks, key=len)
    if def_blocks:
        return max(def_blocks, key=len)
    if valid_blocks:
        return max(valid_blocks, key=len)
    return extract_python_code(text).strip()


def _extract_tests(text: str) -> str:
    if not text or not text.strip():
        return ""
    blocks = re.findall(
        r"```(?:python|py)?[ \t]*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if len(blocks) <= 1:
        return extract_python_code(text).strip()

    test_blocks: list[str] = []
    valid_blocks: list[str] = []
    for block in blocks:
        code = block.strip()
        if not code:
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        valid_blocks.append(code)
        if _extract_test_names_from_tree(tree):
            test_blocks.append(code)

    if test_blocks:
        return max(test_blocks, key=len)
    if valid_blocks:
        return max(valid_blocks, key=len)
    return extract_python_code(text).strip()


def _is_testcase_base(base: ast.expr) -> bool:
    if isinstance(base, ast.Name):
        return base.id == "TestCase"
    if isinstance(base, ast.Attribute):
        return base.attr == "TestCase"
    return False


def _extract_test_names_from_tree(tree: ast.Module) -> list[str]:
    names: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name.startswith("test_"):
            n_req = (
                len(stmt.args.posonlyargs)
                + len(stmt.args.args)
                - len(stmt.args.defaults)
            )
            if n_req == 0:
                names.append(stmt.name)
        elif isinstance(stmt, ast.ClassDef) and any(
            _is_testcase_base(b) for b in stmt.bases
        ):
            for item in stmt.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("test_"):
                    names.append(f"{stmt.name}.{item.name}")
    return names


def _extract_test_names(tests_code: str) -> list[str]:
    if not tests_code or not tests_code.strip():
        return []
    try:
        tree = ast.parse(tests_code)
    except SyntaxError:
        return []
    return _extract_test_names_from_tree(tree)


def _is_stub_body(body: list[ast.stmt]) -> bool:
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
    return {
        sub.id
        for sub in ast.walk(node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store)
    }


def _extract_pattern_names(pattern: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(pattern):
        for cls_name, attr in (
            ("MatchAs", "name"),
            ("MatchStar", "name"),
            ("MatchMapping", "rest"),
        ):
            cls = getattr(ast, cls_name, None)
            if cls is not None and isinstance(sub, cls):
                val = getattr(sub, attr, None)
                if val:
                    names.add(val)
    return names


def _collect_scope_bindings(
    stmts: list[ast.stmt], global_assigned: set[str] | None = None
) -> tuple[set[str], bool]:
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

    def _visit(stmt: ast.stmt) -> None:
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
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(stmt.name)
            for dec in stmt.decorator_list:
                _collect_walrus(dec)
        elif isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                bound.update(_extract_target_names(t))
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
            for s in stmt.body + stmt.orelse:
                _visit(s)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                _collect_walrus(item.context_expr)
                if item.optional_vars is not None:
                    bound.update(_extract_target_names(item.optional_vars))
            for s in stmt.body:
                _visit(s)
        elif isinstance(stmt, (ast.If, ast.While)):
            _collect_walrus(stmt.test)
            for s in stmt.body + stmt.orelse:
                _visit(s)
        elif isinstance(stmt, _TRY_NODES):
            for s in stmt.body:
                _visit(s)
            for h in stmt.handlers:
                if h.name:
                    bound.add(h.name)
                for s in h.body:
                    _visit(s)
            for s in stmt.orelse + stmt.finalbody:
                _visit(s)
        elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            _collect_walrus(stmt.subject)
            for case in stmt.cases:
                bound.update(_extract_pattern_names(case.pattern))
                if case.guard is not None:
                    _collect_walrus(case.guard)
                for s in case.body:
                    _visit(s)
        elif hasattr(ast, "TypeAlias") and isinstance(stmt, ast.TypeAlias):
            if isinstance(stmt.name, ast.Name):
                bound.add(stmt.name.id)
        elif isinstance(stmt, ast.Global):
            declared_globals.update(stmt.names)
        elif isinstance(stmt, (ast.Expr, ast.Return, ast.Assert, ast.Raise, ast.Delete)):
            _collect_walrus(stmt)

    for s in stmts:
        _visit(s)
    if global_assigned is not None and declared_globals:
        global_assigned.update(bound & declared_globals)
    return bound, has_star


def _find_undefined_names(tree: ast.Module) -> list[tuple[int, str]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            return []
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"exec", "eval", "globals", "locals", "vars"}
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
    seen: set[tuple[int, str]] = set()

    def _record(node: ast.AST, name: str) -> None:
        key = (getattr(node, "lineno", 0), name)
        if key not in seen:
            seen.add(key)
            errors.append(key)

    def _param_names(args: ast.arguments) -> set[str]:
        names = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
        if args.vararg:
            names.add(args.vararg.arg)
        if args.kwarg:
            names.add(args.kwarg.arg)
        return names

    def _check_comp(
        generators: list[ast.comprehension], exprs: list[ast.expr], visible: set[str]
    ) -> None:
        comp_visible = set(visible)
        for idx, gen in enumerate(generators):
            _check_expr(gen.iter, visible if idx == 0 else comp_visible)
            comp_visible |= _extract_target_names(gen.target)
            for if_expr in gen.ifs:
                _check_expr(if_expr, comp_visible)
        for e in exprs:
            _check_expr(e, comp_visible)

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
            _check_expr(expr.body, visible | _param_names(expr.args))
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
        stmts: list[ast.stmt], visible: set[str], enclosing: set[str]
    ) -> None:
        for stmt in stmts:
            if isinstance(
                stmt,
                (
                    ast.Import,
                    ast.ImportFrom,
                    ast.Global,
                    ast.Nonlocal,
                    ast.Pass,
                    ast.Break,
                    ast.Continue,
                ),
            ):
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
                fn_visible = enclosing | _param_names(stmt.args) | local_bound
                _check_stmts(stmt.body, fn_visible, fn_visible)
            elif isinstance(stmt, ast.ClassDef):
                for dec in stmt.decorator_list:
                    _check_expr(dec, visible)
                for base in stmt.bases:
                    _check_expr(base, visible)
                for kw in stmt.keywords:
                    _check_expr(kw.value, visible)
                cls_bound, _ = _collect_scope_bindings(stmt.body)
                _check_stmts(stmt.body, visible | cls_bound, enclosing)
            elif isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    _check_expr(t, visible)
                _check_expr(stmt.value, visible)
            elif isinstance(stmt, ast.AnnAssign):
                _check_expr(stmt.target, visible)
                _check_expr(stmt.value, visible)
            elif isinstance(stmt, ast.AugAssign):
                if isinstance(stmt.target, ast.Name):
                    if stmt.target.id not in visible and stmt.target.id not in _BUILTIN_NAMES:
                        _record(stmt.target, stmt.target.id)
                else:
                    _check_expr(stmt.target, visible)
                _check_expr(stmt.value, visible)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _check_expr(stmt.target, visible)
                _check_expr(stmt.iter, visible)
                _check_stmts(stmt.body, visible, enclosing)
                _check_stmts(stmt.orelse, visible, enclosing)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _check_expr(item.context_expr, visible)
                    if item.optional_vars is not None:
                        _check_expr(item.optional_vars, visible)
                _check_stmts(stmt.body, visible, enclosing)
            elif isinstance(stmt, (ast.If, ast.While)):
                _check_expr(stmt.test, visible)
                _check_stmts(stmt.body, visible, enclosing)
                _check_stmts(stmt.orelse, visible, enclosing)
            elif isinstance(stmt, _TRY_NODES):
                _check_stmts(stmt.body, visible, enclosing)
                for h in stmt.handlers:
                    _check_expr(h.type, visible)
                    _check_stmts(h.body, visible, enclosing)
                _check_stmts(stmt.orelse, visible, enclosing)
                _check_stmts(stmt.finalbody, visible, enclosing)
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                _check_expr(stmt.subject, visible)
                for case in stmt.cases:
                    _check_expr(case.guard, visible)
                    _check_stmts(case.body, visible, enclosing)
            else:
                for child in ast.iter_child_nodes(stmt):
                    _check_expr(child, visible)

    _check_stmts(tree.body, set(mod_bindings), set(mod_bindings))
    return errors


def _compare_signature(
    expected: FunctionContract,
    actual_node: ast.FunctionDef | ast.AsyncFunctionDef,
    qualname: str,
) -> list[str]:
    actual = _build_function_contract(actual_node)
    issues: list[str] = []
    if expected.is_async != actual.is_async:
        issues.append(
            f"Function '{qualname}' async mismatch (required: `{expected.raw_header}`)."
        )
    for attr in ("posonlyargs", "args", "kwonlyargs", "vararg", "kwarg"):
        exp_val = getattr(expected, attr)
        act_val = getattr(actual, attr)
        if exp_val != act_val:
            issues.append(
                f"Signature mismatch for '{qualname}' ({attr}): expected {exp_val!r}, "
                f"got {act_val!r} (required: `{expected.raw_header}`)."
            )
    missing_pos = sorted(expected.pos_default_params - actual.pos_default_params)
    if missing_pos:
        issues.append(
            f"Missing default(s) in '{qualname}' for {missing_pos} "
            f"(required: `{expected.raw_header}`)."
        )
    missing_kw = sorted(expected.kw_default_params - actual.kw_default_params)
    if missing_kw:
        issues.append(
            f"Missing keyword-only default(s) in '{qualname}' for {missing_kw} "
            f"(required: `{expected.raw_header}`)."
        )
    return issues


def _audit_solution_ast(
    code: str, contract: StarterContract
) -> tuple[int, list[str]]:
    """Return (severity, defects): 0=clean, 1=minor constant, 2=contract/NameError, 3=syntax/empty."""
    if not code or not code.strip():
        return 3, ["Generated solution is empty."]
    try:
        tree = ast.parse(code)
        compile(tree, "<solution>", "exec")
    except SyntaxError as exc:
        return 3, [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    hard_defects: list[str] = []
    minor_defects: list[str] = []

    top_defs: dict[str, ast.stmt] = {}
    defined_consts: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_defs[stmt.name] = stmt
        elif isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if isinstance(t, ast.Name):
                    top_defs[t.id] = stmt
                    defined_consts.add(t.id)
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                top_defs[stmt.target.id] = stmt
                defined_consts.add(stmt.target.id)

    for fname, expected in contract.functions.items():
        node = top_defs.get(fname)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            hard_defects.append(
                f"Missing required function '{fname}' (required: `{expected.raw_header}`)."
            )
            continue
        hard_defects.extend(_compare_signature(expected, node, fname))
        if _is_stub_body(node.body):
            hard_defects.append(f"Function '{fname}' has an empty or stub body.")

    for cname, expected_cls in contract.classes.items():
        node = top_defs.get(cname)
        if not isinstance(node, ast.ClassDef):
            hard_defects.append(f"Missing required class '{cname}'.")
            continue
        methods = {
            item.name: item
            for item in node.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for mname, exp_m in expected_cls.methods.items():
            mnode = methods.get(mname)
            if mnode is None:
                hard_defects.append(
                    f"Missing required method '{cname}.{mname}' (required: `{exp_m.raw_header}`)."
                )
                continue
            hard_defects.extend(_compare_signature(exp_m, mnode, f"{cname}.{mname}"))
            if _is_stub_body(mnode.body):
                hard_defects.append(f"Method '{cname}.{mname}' has a stub body.")

    for lineno, name in _find_undefined_names(tree)[:6]:
        hard_defects.append(
            f"Line {lineno}: Undefined name '{name}' (would raise NameError at runtime)."
        )

    for const_name in sorted(contract.constants):
        if const_name not in defined_consts:
            minor_defects.append(
                f"Missing starter module-level constant '{const_name}'."
            )

    if hard_defects:
        return 2, hard_defects + minor_defects
    if minor_defects:
        return 1, minor_defects
    return 0, []


def _check_sandbox_load(solution: str) -> tuple[bool, str, bool]:
    """Verify solution loads in sandbox. Returns (ok, error_msg, is_infra)."""
    runner = f"""import json, sys, tempfile, os, traceback
try:
    import matplotlib
    matplotlib.use("Agg")
except Exception:
    pass
_orig_cwd = os.getcwd()
try:
    with tempfile.TemporaryDirectory() as _tmp:
        os.chdir(_tmp)
        ns = {{"__name__": "solution"}}
        exec(compile({solution!r}, "<solution>", "exec"), ns)
except BaseException as e:
    payload = {{
        "exc": type(e).__name__,
        "tb": traceback.format_exc()[-400:],
    }}
    sys.stderr.write("\\n<<<VR>>>" + json.dumps(payload) + "<<<ENDVR>>>\\n")
    sys.exit(1)
finally:
    try:
        os.chdir(_orig_cwd)
    except Exception:
        pass
"""
    ok, err = run_python_sandbox(runner, timeout_sec=10)
    if ok:
        return True, "", False
    match = _VR_MARKER_RE.search(err or "")
    if not match:
        return False, (err or "Sandbox load failed.")[-400:], True
    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError:
        return False, (err or "Malformed load error.")[-400:], True
    exc_name = str(data.get("exc", ""))
    is_infra = exc_name in {"MemoryError", "PermissionError", "TimeoutError"}
    return False, str(data.get("tb", "")) or exc_name, is_infra


def _run_verification(
    solution: str, tests: str, expected_names: list[str]
) -> VerifyResult:
    """Execute expected tests against solution in an isolated sandbox.

    Contract-safe exit protocol:
    - Exit 0 (ok=True) is reachable ONLY if solution loaded, tests loaded,
      len(expected_names) > 0, and EVERY test in expected_names executed and passed.
    - Any load failure, missing test, test failure, or BaseException (including SystemExit)
      writes a compact JSON payload to stderr and exits with code 1.
    """
    if not solution.strip():
        return VerifyResult(status="solution_load_error", summary="Empty solution.")
    if not tests.strip() or not expected_names:
        return VerifyResult(
            status="no_tests", summary="No runnable test functions extracted."
        )

    runner = f"""import json, os, sys, tempfile, traceback, types, unittest
try:
    import matplotlib
    matplotlib.use("Agg")
except Exception:
    pass

def _emit_and_fail(payload):
    sys.stderr.write("\\n<<<VR>>>" + json.dumps(payload) + "<<<ENDVR>>>\\n")
    sys.exit(1)

def _run_tc(cls, method_name):
    tc = cls(method_name)
    tc.setUp()
    try:
        getattr(tc, method_name)()
    finally:
        tc.tearDown()

_orig_cwd = os.getcwd()
expected_names = {expected_names!r}
with tempfile.TemporaryDirectory() as _root:
    os.chdir(_root)
    sol_ns = {{"__name__": "solution"}}
    try:
        exec(compile({solution!r}, "<solution>", "exec"), sol_ns)
    except BaseException as e:
        _emit_and_fail({{
            "status": "solution_load_error",
            "exc": type(e).__name__,
            "summary": traceback.format_exc()[-500:],
        }})

    _sol_mod = types.ModuleType("solution")
    _sol_mod.__dict__.update(sol_ns)
    sys.modules["solution"] = _sol_mod

    test_ns = dict(sol_ns)
    test_ns["__name__": "tests" if False else "__name__"] = "tests"
    try:
        exec(compile({tests!r}, "<tests>", "exec"), test_ns)
    except BaseException as e:
        _emit_and_fail({{
            "status": "test_load_error",
            "exc": type(e).__name__,
            "summary": traceback.format_exc()[-400:],
        }})

    passed = []
    failed = []
    infra = []
    ran_count = 0

    for idx, tname in enumerate(expected_names):
        fn = None
        if "." in tname:
            cls_name, m_name = tname.split(".", 1)
            cls_obj = test_ns.get(cls_name)
            if (
                isinstance(cls_obj, type)
                and issubclass(cls_obj, unittest.TestCase)
                and hasattr(cls_obj, m_name)
            ):
                fn = lambda c=cls_obj, m=m_name: _run_tc(c, m)
        else:
            cand = test_ns.get(tname)
            if callable(cand) and cand is not sol_ns.get(tname):
                fn = cand

        if fn is None:
            continue

        ran_count += 1
        sub_dir = os.path.join(_root, f"t_{{idx}}")
        os.makedirs(sub_dir, exist_ok=True)
        os.chdir(sub_dir)
        try:
            fn()
            passed.append(tname)
        except BaseException as e:
            frames = traceback.extract_tb(e.__traceback__)
            in_sol = any(f.filename == "<solution>" for f in frames)
            innermost = frames[-1].filename if frames else ""
            in_lib = in_sol and innermost not in ("<solution>", "<tests>", "")
            exc_name = type(e).__name__
            tb_short = traceback.format_exc()[-260:]
            entry = {{
                "name": tname,
                "exc": exc_name,
                "in_solution": in_sol,
                "in_library": in_lib,
                "innermost": os.path.basename(innermost) if innermost else "",
                "tb": tb_short,
            }}
            if isinstance(e, (MemoryError, PermissionError, TimeoutError)) or (
                not in_sol and isinstance(e, (ImportError, ModuleNotFoundError))
            ):
                infra.append(entry)
            else:
                failed.append(entry)
        finally:
            os.chdir(_root)
            try:
                import matplotlib.pyplot as _plt
                _plt.close("all")
            except Exception:
                pass

    os.chdir(_orig_cwd)
    if ran_count == 0:
        _emit_and_fail({{"status": "no_tests", "summary": "No runnable tests executed."}})
    if failed or infra or len(passed) != len(expected_names):
        _emit_and_fail({{
            "status": "failures_found" if failed else ("infra_failure" if infra else "invalid_verification"),
            "passed": passed,
            "failed": failed[:6],
            "infra": infra[:4],
        }})
"""
    ok, err = run_python_sandbox(runner, timeout_sec=10)
    if ok:
        return VerifyResult(status="all_passed", passed=list(expected_names))

    match = _VR_MARKER_RE.search(err or "")
    if not match:
        return VerifyResult(
            status="infra_failure",
            summary=(err or "Sandbox execution failed or timed out.")[-500:],
        )

    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError:
        return VerifyResult(
            status="invalid_verification",
            summary="Malformed verification payload.",
        )

    status = str(data.get("status", "invalid_verification"))
    if status == "solution_load_error":
        exc_name = str(data.get("exc", ""))
        if exc_name in {"MemoryError", "PermissionError", "TimeoutError"}:
            return VerifyResult(status="infra_failure", summary=str(data.get("summary", "")))
        return VerifyResult(
            status="solution_load_error", summary=str(data.get("summary", ""))
        )

    return VerifyResult(
        status=status,
        passed=list(data.get("passed", [])),
        failed=list(data.get("failed", [])),
        infra=list(data.get("infra", [])),
        summary=str(data.get("summary", "")),
    )


def _classify_objective_failures(failed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return failures that represent clear runtime/API crashes inside the solution."""
    objective: list[dict[str, Any]] = []
    for item in failed:
        exc = str(item.get("exc", ""))
        if exc in _NETWORK_OR_OS_EXCS:
            continue
        in_sol = bool(item.get("in_solution"))
        in_lib = bool(item.get("in_library"))
        if in_sol and exc in _OBJECTIVE_SOLUTION_EXCS:
            objective.append(item)
        elif in_lib and exc in _OBJECTIVE_LIBRARY_EXCS:
            objective.append(item)
    return objective


def _needs_api_introspection(failed: list[dict[str, Any]]) -> bool:
    for item in failed:
        exc = str(item.get("exc", ""))
        tb = str(item.get("tb", "")).lower()
        if item.get("in_library") or exc in {
            "AttributeError",
            "TypeError",
            "RuntimeError",
            "ImportError",
            "ModuleNotFoundError",
        }:
            return True
        if any(k in tb for k in ("engine", "writer", "unexpected keyword", "no attribute", "vocabulary", "deprecated")):
            return True
    return False


def _get_api_reference(row: DataSetRow, max_chars: int = 1600) -> str:
    try:
        docs = introspect_libs(row.libs, row.instruction_prompt)
    except Exception:
        return ""
    if not isinstance(docs, str) or not docs.strip():
        return ""
    cleaned = docs.strip()
    return cleaned[:max_chars] + ("..." if len(cleaned) > max_chars else "")


def _parse_adjudication(
    text: str, actual_failed_names: set[str]
) -> tuple[bool, set[str], str]:
    """Parse adjudicator output into (confirmed, valid_failing_tests, summary)."""
    if not text or not text.strip():
        return False, set(), ""

    verdict_match = re.search(
        r"(?im)^\s*\*{0,2}VERDICT\*{0,2}\s*:\s*\*{0,2}(CONFIRMED_DEFECT|NO_DEFECT)\*{0,2}\b",
        text,
    )
    if not verdict_match or verdict_match.group(1).upper() != "CONFIRMED_DEFECT":
        return False, set(), ""

    valid_tests: set[str] = set()
    vt_match = re.search(
        r"(?im)^\s*\*{0,2}VALID_FAILING_TESTS\*{0,2}\s*:\s*(.+)$", text
    )
    if vt_match:
        raw_list = vt_match.group(1).strip()
        if raw_list.upper() not in {"NONE", "N/A", ""}:
            for token in re.split(r"[,\s]+", raw_list):
                clean = token.strip("`*\"'[]()")
                if clean in actual_failed_names:
                    valid_tests.add(clean)

    # Fallback: match mentioned test names if the model formatted them on bullet lines.
    if not valid_tests:
        for fname in actual_failed_names:
            if re.search(rf"\b{re.escape(fname)}\b", text):
                valid_tests.add(fname)

    if not valid_tests:
        return False, set(), ""

    sum_match = re.search(
        r"(?ims)^\s*\*{0,2}DEFECT_SUMMARY\*{0,2}\s*:\s*(.+)$", text
    )
    summary = sum_match.group(1).strip() if sum_match else text.strip()
    return True, valid_tests, summary[:1400]


class RegressionAwareRepairHarness(AgenticHarness):
    """Preserves a strong initial draft and accepts minimal repairs only with verified non-regression."""

    MAX_CALLS = 4

    def _build_draft_prompt(self, row: DataSetRow) -> str:
        _ = parse_libs_field(row.libs)
        return (
            f"{row.instruction_prompt.strip()}\n\n"
            "Before coding, briefly consider the exact input/output contract, starter imports, "
            "starter function signature and constants, and edge cases (including empty or "
            "degenerate inputs). Keep the solution direct and faithful to the specification "
            "without adding unrequested behavior or extra exceptions, and provide the complete "
            "self-contained code in a single ```python ... ``` block."
        )

    def _build_test_prompt(self, row: DataSetRow, libs: list[str]) -> str:
        return (
            f"{row.instruction_prompt.strip()}\n\n"
            f"Available libraries for this task: {libs}.\n"
            "Write 4 to 6 concise, self-contained `def test_*():` functions to independently "
            "verify a solution using ONLY the specification above.\n"
            "Rules:\n"
            "- Assume the starter function/class and constants are already defined in globals "
            "(do NOT redefine them or import from an external solution module).\n"
            "- Cover: (1) basic valid input(s), (2) explicitly specified return types/shapes/"
            "columns/keys/labels, (3) empty, zero, or degenerate input(s), and (4) explicitly "
            "documented exception conditions.\n"
            "- Do NOT assert exact values of unseeded random outputs or undocumented error/title/"
            "filename wording.\n"
            "- Do NOT make live external network calls (use unittest.mock if web requests are needed).\n"
            "- Write any temporary files in the current directory and do NOT call unittest.main() or sys.exit().\n"
            "Return ONLY one ```python ... ``` block."
        )

    def _build_adjudicate_prompt(
        self,
        row: DataSetRow,
        draft_code: str,
        tests_code: str,
        failed: list[dict[str, Any]],
    ) -> str:
        failures_json = json.dumps(failed, indent=2)[:1800]
        return (
            "You are a conservative verifier checking whether failing self-tests expose a "
            "REAL violation of the original problem specification or are merely flawed/over-strict tests.\n\n"
            f"ORIGINAL SPECIFICATION:\n{row.instruction_prompt.strip()}\n\n"
            f"CANDIDATE SOLUTION:\n```python\n{draft_code}\n```\n\n"
            f"SELF-TESTS:\n```python\n{tests_code[:2800]}\n```\n\n"
            f"FAILURES:\n{failures_json}\n\n"
            "Rules:\n"
            "- Treat the self-tests as potentially incorrect.\n"
            "- Confirm a defect ONLY when the candidate solution clearly violates an explicit "
            "requirement of the specification or fails due to an incompatible installed library API.\n"
            "- Do NOT confirm failures caused by undocumented expectations, unseeded randomness, "
            "missing network access in the sandbox, or invalid test inputs.\n"
            "- When evidence is inconclusive, output VERDICT: NO_DEFECT.\n\n"
            "Respond using EXACTLY this format:\n"
            "VERDICT: CONFIRMED_DEFECT or NO_DEFECT\n"
            "VALID_FAILING_TESTS: comma-separated test names (or NONE)\n"
            "DEFECT_SUMMARY: concise description of the confirmed spec violation and minimal fix"
        )

    def _build_repair_prompt(
        self,
        row: DataSetRow,
        draft_code: str,
        defect_evidence: str,
        passed_tests: list[str],
        api_ref: str = "",
    ) -> str:
        sections = [
            "Generate a MINIMALLY MODIFIED version of the Python solution below to fix ONLY "
            "the confirmed defect(s) while preserving all working behavior.",
            f"ORIGINAL SPECIFICATION:\n{row.instruction_prompt.strip()}",
            f"CURRENT SOLUTION (PRESERVE WORKING PARTS):\n```python\n{draft_code}\n```",
            f"CONFIRMED DEFECT(S) TO FIX:\n{defect_evidence}",
        ]
        if passed_tests:
            sections.append(
                "ALREADY-PASSING VERIFICATION TESTS (MUST NOT BREAK):\n- "
                + "\n- ".join(passed_tests)
            )
        if api_ref:
            sections.append(
                f"INSTALLED LIBRARY API REFERENCE:\n{api_ref}"
            )
        sections.append(
            "Minimal-Edit Rules:\n"
            "- Change ONLY the lines needed to resolve the confirmed defect(s).\n"
            "- Preserve the exact starter function/class signature, parameter names, default values, "
            "and starter module-level constants.\n"
            "- Do NOT rewrite unrelated logic or add unrequested exceptions/behaviors.\n"
            "- Return ONLY one complete, self-contained ```python ... ``` block."
        )
        return "\n\n".join(sections)

    def _accept_repair(
        self,
        draft_ast_sev: int,
        draft_ast_defects: list[str],
        draft_load_ok: bool,
        draft_ver: VerifyResult | None,
        rep_code: str,
        contract: StarterContract,
        tests: str,
        test_names: list[str],
        required_resolved_tests: set[str] | None,
        trace: TaskTrace,
    ) -> tuple[bool, VerifyResult | None]:
        """Strict regression-aware acceptance gate comparing repaired code against draft."""
        if not rep_code or not rep_code.strip():
            trace.error_history.append("Repair rejected: empty repaired solution.")
            return False, None

        rep_ast_sev, rep_ast_defects = _audit_solution_ast(rep_code, contract)
        if rep_ast_sev >= 3:
            trace.error_history.append(
                f"Repair rejected due to syntax error: {rep_ast_defects}"
            )
            return False, None

        # Static contract must not regress.
        if (rep_ast_sev, len(rep_ast_defects)) > (
            draft_ast_sev,
            len(draft_ast_defects),
        ):
            trace.error_history.append(
                f"Repair rejected due to static regression: {rep_ast_defects}"
            )
            return False, None

        rep_load_ok, rep_load_err, _ = _check_sandbox_load(rep_code)
        if not rep_load_ok:
            trace.error_history.append(
                f"Repair rejected due to load failure: {rep_load_err[:250]}"
            )
            return False, None

        # If tests were not available/conclusive, accept ONLY when a concrete static/load
        # defect on the draft was strictly resolved.
        if draft_ver is None or draft_ver.status not in {
            "all_passed",
            "failures_found",
            "solution_load_error",
        }:
            improved_static = (not draft_load_ok and rep_load_ok) or (
                (rep_ast_sev, len(rep_ast_defects))
                < (draft_ast_sev, len(draft_ast_defects))
            )
            if not improved_static:
                trace.error_history.append(
                    "Repair rejected: inconclusive verification with no static improvement."
                )
            return improved_static, None

        re_ver = _run_verification(rep_code, tests, test_names)
        if re_ver.status not in {"all_passed", "failures_found"}:
            trace.error_history.append(
                f"Repair rejected: inconclusive re-verification ({re_ver.status})."
            )
            return False, re_ver

        draft_passed = set(draft_ver.passed)
        rep_passed = set(re_ver.passed)
        draft_failed = draft_ver.failed_names
        rep_failed = re_ver.failed_names

        # Hard non-regression requirement: every previously passing test must still pass,
        # and no previously non-failing test may newly fail.
        if not draft_passed.issubset(rep_passed):
            broken = sorted(draft_passed - rep_passed)
            trace.error_history.append(
                f"Repair rejected: broke previously passing test(s): {broken}"
            )
            return False, re_ver

        if draft_ver.status in {"all_passed", "failures_found"}:
            newly_failed = rep_failed - draft_failed
            if newly_failed:
                trace.error_history.append(
                    f"Repair rejected: introduced new failing test(s): {sorted(newly_failed)}"
                )
                return False, re_ver

        # Must resolve at least one identified defect.
        if draft_ver.status == "solution_load_error":
            return True, re_ver

        if draft_ver.status == "all_passed":
            # Repair was triggered only by static contract defects; require strict static fix.
            improved_static = (rep_ast_sev, len(rep_ast_defects)) < (
                draft_ast_sev,
                len(draft_ast_defects),
            )
            if not improved_static:
                trace.error_history.append(
                    "Repair rejected: static contract defect not resolved."
                )
            return improved_static, re_ver

        # draft_ver.status == "failures_found"
        if required_resolved_tests:
            resolved_targets = required_resolved_tests & rep_passed
            if not resolved_targets:
                trace.error_history.append(
                    "Repair rejected: none of the confirmed failing tests were resolved."
                )
                return False, re_ver

        strictly_better_tests = (re_ver.status == "all_passed") or (
            len(rep_passed) > len(draft_passed) and len(rep_failed) < len(draft_failed)
        )
        strictly_better_static = (rep_ast_sev, len(rep_ast_defects)) < (
            draft_ast_sev,
            len(draft_ast_defects),
        )
        if strictly_better_tests or strictly_better_static:
            return True, re_ver

        trace.error_history.append(
            "Repair rejected: failed to resolve identified defect without regression."
        )
        return False, re_ver

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="RegressionAwareRepairHarness",
        )

        libs = parse_libs_field(row.libs)
        contract = _extract_starter_contract(row.instruction_prompt)
        expected_names = contract.entry_names

        # Call 1: Generate clean, faithful initial draft.
        raw_draft = client.generate(
            self._build_draft_prompt(row),
            usage=trace.usage,
            max_output_tokens=8192,
        )
        calls_used = 1
        draft = _extract_solution(raw_draft, expected_names)

        draft_ast_sev, draft_ast_defects = _audit_solution_ast(draft, contract)
        draft_load_ok = False
        draft_load_err = ""
        if draft_ast_sev < 3:
            draft_load_ok, draft_load_err, load_is_infra = _check_sandbox_load(draft)
            if not draft_load_ok and load_is_infra:
                # Treat infra load error as inconclusive rather than a code defect.
                draft_load_ok = True
                draft_load_err = ""

        if draft_ast_defects:
            trace.error_history.extend(draft_ast_defects)
        if draft_load_err:
            trace.error_history.append(f"Draft load error: {draft_load_err[:300]}")

        # Early rescue ONLY if draft has syntax/load failure so tests can actually run.
        if (draft_ast_sev >= 3 or not draft_load_ok) and calls_used < self.MAX_CALLS:
            evidence_lines = list(draft_ast_defects)
            if draft_load_err:
                evidence_lines.append(f"Module load error:\n{draft_load_err}")
            raw_fix = client.generate(
                self._build_repair_prompt(
                    row,
                    draft,
                    "\n".join(f"- {e}" for e in evidence_lines),
                    passed_tests=[],
                ),
                usage=trace.usage,
                max_output_tokens=8192,
            )
            calls_used += 1
            rescued = _extract_solution(raw_fix, expected_names)
            if rescued:
                r_sev, r_defects = _audit_solution_ast(rescued, contract)
                r_load_ok, _, _ = (
                    _check_sandbox_load(rescued) if r_sev < 3 else (False, "", False)
                )
                if r_sev < 3 and r_load_ok:
                    draft = rescued
                    draft_ast_sev = r_sev
                    draft_ast_defects = r_defects
                    draft_load_ok = True
                    draft_load_err = ""
                else:
                    trace.error_history.append(
                        "Early syntax/load rescue rejected; keeping original draft."
                    )

        # Call 2 (or 3 if rescued): Independent spec-derived verification suite.
        tests = ""
        test_names: list[str] = []
        ver: VerifyResult | None = None
        if draft_ast_sev < 3 and draft_load_ok and calls_used < self.MAX_CALLS:
            raw_tests = client.generate(
                self._build_test_prompt(row, libs),
                usage=trace.usage,
                max_output_tokens=2048,
            )
            calls_used += 1
            tests = _extract_tests(raw_tests)
            test_names = _extract_test_names(tests)
            ver = _run_verification(draft, tests, test_names)
            if ver.status != "all_passed":
                summary = (
                    json.dumps(ver.failed)[:500]
                    if ver.failed
                    else ver.summary[:400] or ver.status
                )
                trace.error_history.append(f"Verification ({ver.status}): {summary}")

        final_code = draft

        # Decide whether a concrete defect warrants a minimally modified repair.
        has_static_defect = draft_ast_sev > 0
        objective_failures = (
            _classify_objective_failures(ver.failed)
            if ver is not None and ver.status == "failures_found"
            else []
        )
        has_load_defect = ver is not None and ver.status == "solution_load_error"

        # Path 1: Objective defect already confirmed (static contract defect, load crash,
        # or unambiguous runtime/library crash inside the solution).
        if (
            has_static_defect or has_load_defect or objective_failures
        ) and calls_used < self.MAX_CALLS:
            defect_parts: list[str] = []
            if draft_ast_defects:
                defect_parts.append(
                    "Static Contract Defects:\n"
                    + "\n".join(f"- {d}" for d in draft_ast_defects)
                )
            if has_load_defect and ver is not None:
                defect_parts.append(f"Solution Load Error:\n{ver.summary}")
            if objective_failures:
                defect_parts.append(
                    "Confirmed Runtime/API Failures:\n"
                    + json.dumps(objective_failures, indent=2)[:1500]
                )

            api_ref = (
                _get_api_reference(row)
                if _needs_api_introspection(objective_failures) or has_load_defect
                else ""
            )
            passed_list = ver.passed if ver is not None else []
            target_test_names = {
                str(f.get("name", "")) for f in objective_failures if f.get("name")
            }

            raw_rep = client.generate(
                self._build_repair_prompt(
                    row,
                    draft,
                    "\n\n".join(defect_parts),
                    passed_tests=passed_list,
                    api_ref=api_ref,
                ),
                usage=trace.usage,
                max_output_tokens=8192,
            )
            calls_used += 1
            repaired = _extract_solution(raw_rep, expected_names)

            accepted, _ = self._accept_repair(
                draft_ast_sev=draft_ast_sev,
                draft_ast_defects=draft_ast_defects,
                draft_load_ok=draft_load_ok,
                draft_ver=ver,
                rep_code=repaired,
                contract=contract,
                tests=tests,
                test_names=test_names,
                required_resolved_tests=target_test_names or None,
                trace=trace,
            )
            if accepted:
                final_code = repaired

        # Path 2: Ambiguous test failures only (e.g., AssertionError or explicit raise).
        # Adjudicate conservatively against the specification before touching the draft.
        elif (
            ver is not None
            and ver.status == "failures_found"
            and ver.failed
            and calls_used + 2 <= self.MAX_CALLS
        ):
            raw_adj = client.generate(
                self._build_adjudicate_prompt(row, draft, tests, ver.failed),
                usage=trace.usage,
                max_output_tokens=1024,
            )
            calls_used += 1
            confirmed, valid_failing_tests, defect_summary = _parse_adjudication(
                raw_adj, ver.failed_names
            )

            if confirmed and valid_failing_tests and calls_used < self.MAX_CALLS:
                confirmed_entries = [
                    f for f in ver.failed if f.get("name") in valid_failing_tests
                ]
                evidence = (
                    f"Confirmed Specification Defect:\n{defect_summary}\n\n"
                    f"Confirmed Failing Test Tracebacks:\n"
                    f"{json.dumps(confirmed_entries, indent=2)[:1200]}"
                )
                api_ref = (
                    _get_api_reference(row)
                    if _needs_api_introspection(confirmed_entries)
                    else ""
                )
                raw_rep = client.generate(
                    self._build_repair_prompt(
                        row,
                        draft,
                        evidence,
                        passed_tests=ver.passed,
                        api_ref=api_ref,
                    ),
                    usage=trace.usage,
                    max_output_tokens=8192,
                )
                calls_used += 1
                repaired = _extract_solution(raw_rep, expected_names)

                accepted, _ = self._accept_repair(
                    draft_ast_sev=draft_ast_sev,
                    draft_ast_defects=draft_ast_defects,
                    draft_load_ok=draft_load_ok,
                    draft_ver=ver,
                    rep_code=repaired,
                    contract=contract,
                    tests=tests,
                    test_names=test_names,
                    required_resolved_tests=valid_failing_tests,
                    trace=trace,
                )
                if accepted:
                    final_code = repaired
            else:
                trace.error_history.append(
                    "Adjudication inconclusive or test defect; preserving original draft."
                )

        trace.final_solution = final_code
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
