import ast
import builtins
from dataclasses import dataclass, field
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


_MOCK_ARTIFACT_NAMES = {"MagicMock", "Mock", "AsyncMock", "NonCallableMock"}
_CLEANUP_CALL_ATTRS = {"close", "remove", "unlink", "rmdir", "rmtree", "terminate", "kill"}
_BUILTIN_NAMES = set(dir(builtins)) | {
    "__name__",
    "__file__",
    "__doc__",
    "__package__",
    "__builtins__",
    "__spec__",
    "__annotations__",
    "__loader__",
}

_TEST_RUNNER_EPILOGUE = r'''
import os as _r_os
import sys as _r_sys
import tempfile as _r_tempfile
import traceback as _r_tb
import unittest as _r_ut


class _HarnessResult(_r_ut.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_names = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_names.append(getattr(test, "_testMethodName", str(test)))


def _harness_test_name(_t):
    return getattr(_t, "_testMethodName", str(_t))


def _harness_run_tests():
    _loader = _r_ut.TestLoader()
    _suite = _r_ut.TestSuite()
    for _obj in list(globals().values()):
        if isinstance(_obj, type) and issubclass(_obj, _r_ut.TestCase) and _obj is not _r_ut.TestCase:
            _suite.addTests(_loader.loadTestsFromTestCase(_obj))
    _orig_cwd = _r_os.getcwd()
    with _r_tempfile.TemporaryDirectory() as _tmp:
        _r_os.chdir(_tmp)
        try:
            if _suite.countTestCases() > 0:
                _runner = _r_ut.TextTestRunner(
                    stream=_r_sys.stderr,
                    verbosity=0,
                    resultclass=_HarnessResult,
                )
                _res = _runner.run(_suite)
                _ran = _res.testsRun
                _failed = len(_res.failures)
                _errors = len(_res.errors)
                _passed = len(_res.passed_names)
                if _ran == 0:
                    _r_sys.stderr.write(
                        "No unittest methods executed.\n"
                        "PASS_TESTS:\nFAIL_TESTS:\nERROR_TESTS:\n"
                        "TEST_SUMMARY: ran=0 passed=0 failed=0 errors=1\n"
                    )
                    _r_sys.exit(1)
                if not _res.wasSuccessful():
                    _parts = []
                    for _t, _tb in _res.errors[:4]:
                        _parts.append(f"=== ERROR {_harness_test_name(_t)} ===\n{_tb[-1100:]}")
                    for _t, _tb in _res.failures[:4]:
                        _parts.append(f"=== FAIL {_harness_test_name(_t)} ===\n{_tb[-1100:]}")
                    _fail_names = [_harness_test_name(_t) for _t, _ in _res.failures]
                    _err_names = [_harness_test_name(_t) for _t, _ in _res.errors]
                    _r_sys.stderr.write("\n".join(_parts) + "\n")
                    _r_sys.stderr.write(f"PASS_TESTS: {','.join(_res.passed_names)}\n")
                    _r_sys.stderr.write(f"FAIL_TESTS: {','.join(_fail_names)}\n")
                    _r_sys.stderr.write(f"ERROR_TESTS: {','.join(_err_names)}\n")
                    _r_sys.stderr.write(
                        f"TEST_SUMMARY: ran={_ran} passed={_passed} failed={_failed} errors={_errors}\n"
                    )
                    _r_sys.exit(1)
            else:
                _fns = [
                    (_n, _f)
                    for _n, _f in list(globals().items())
                    if _n.startswith("test_") and callable(_f)
                ]
                if not _fns:
                    _r_sys.stderr.write(
                        "No test functions found.\n"
                        "PASS_TESTS:\nFAIL_TESTS:\nERROR_TESTS:\n"
                        "TEST_SUMMARY: ran=0 passed=0 failed=0 errors=1\n"
                    )
                    _r_sys.exit(1)
                _pass_names = []
                _fail_names = []
                _err_names = []
                _parts = []
                for _n, _f in _fns:
                    try:
                        _f()
                        _pass_names.append(_n)
                    except AssertionError:
                        _fail_names.append(_n)
                        _parts.append(f"=== FAIL {_n} ===\n{_r_tb.format_exc()[-1100:]}")
                    except Exception:
                        _err_names.append(_n)
                        _parts.append(f"=== ERROR {_n} ===\n{_r_tb.format_exc()[-1100:]}")
                if _fail_names or _err_names:
                    _r_sys.stderr.write("\n".join(_parts[:6]) + "\n")
                    _r_sys.stderr.write(f"PASS_TESTS: {','.join(_pass_names)}\n")
                    _r_sys.stderr.write(f"FAIL_TESTS: {','.join(_fail_names)}\n")
                    _r_sys.stderr.write(f"ERROR_TESTS: {','.join(_err_names)}\n")
                    _r_sys.stderr.write(
                        f"TEST_SUMMARY: ran={len(_fns)} passed={len(_pass_names)} "
                        f"failed={len(_fail_names)} errors={len(_err_names)}\n"
                    )
                    _r_sys.exit(1)
        finally:
            try:
                import matplotlib.pyplot as _r_plt
                _r_plt.close("all")
            except Exception:
                pass
            _r_os.chdir(_orig_cwd)


_harness_run_tests()
'''


@dataclass
class _StarterContract:
    func_name: str = "task_func"
    pos_args: list[str] = field(default_factory=list)
    kwonly_args: list[str] = field(default_factory=list)
    has_vararg: bool = False
    has_kwarg: bool = False
    starter_imports: dict[str, str] = field(default_factory=dict)
    starter_constants: list[str] = field(default_factory=list)


@dataclass
class _StaticReport:
    hard_errors: list[str] = field(default_factory=list)
    unused_params: list[str] = field(default_factory=list)
    guard_only_params: list[str] = field(default_factory=list)
    starter_clues: list[str] = field(default_factory=list)
    broad_except_notes: list[str] = field(default_factory=list)

    @property
    def param_issue_count(self) -> int:
        return len(self.unused_params) + len(self.guard_only_params)

    @property
    def diagnostic_notes(self) -> list[str]:
        notes: list[str] = []
        if self.unused_params:
            notes.append(f"Unused parameter(s): {', '.join(self.unused_params)}.")
        for p in self.guard_only_params:
            notes.append(
                f"Parameter `{p}` is only checked in a raise/assert guard and never used in computation."
            )
        notes.extend(self.starter_clues)
        notes.extend(self.broad_except_notes)
        return notes


@dataclass
class _TestOutcome:
    ran_ok: bool = False
    ran: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    passed_tests: set[str] = field(default_factory=set)
    failed_tests: set[str] = field(default_factory=set)
    error_tests: set[str] = field(default_factory=set)
    raw_output: str = ""

    @property
    def score(self) -> tuple[int, int, int, int]:
        if not self.ran_ok or self.ran <= 0:
            return (0, -999999, -999999, 0)
        return (1, -self.errors, -(self.failed + self.errors), self.passed)

    @property
    def failure_class(self) -> str:
        if not self.ran_ok:
            return "TEST_SETUP_OR_IMPORT_ERROR"
        if self.errors > 0 and self.failed == 0:
            return "RUNTIME_ERROR"
        if self.failed > 0 and self.errors == 0:
            return "ASSERTION_MISMATCH"
        return "MIXED"


def _truncate_text(text: str, max_chars: int) -> str:
    if not text or len(text) <= max_chars:
        return text or ""
    cut = text.rfind("\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = max_chars
    return text[:cut] + "\n... (truncated)"


def _is_valid_python(code: str) -> bool:
    if not code or not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _extract_code_safe(raw_text: str) -> str:
    code = extract_python_code(raw_text or "")
    if _is_valid_python(code):
        return code
    fenced = re.findall(
        r"```(?:python)?\s*\n(.*?)```",
        raw_text or "",
        flags=re.DOTALL | re.IGNORECASE,
    )
    for block in reversed(fenced):
        cand = block.strip()
        if _is_valid_python(cand):
            return cand
    return code


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if (
        not isinstance(test, ast.Compare)
        or len(test.ops) != 1
        or len(test.comparators) != 1
        or not isinstance(test.ops[0], ast.Eq)
    ):
        return False
    left, right = test.left, test.comparators[0]

    def _is_name_dunder(n: ast.AST) -> bool:
        return isinstance(n, ast.Name) and n.id == "__name__"

    def _is_main_str(n: ast.AST) -> bool:
        return isinstance(n, ast.Constant) and n.value == "__main__"

    return (_is_name_dunder(left) and _is_main_str(right)) or (
        _is_main_str(left) and _is_name_dunder(right)
    )


def _extract_starter_block(instruction_prompt: str) -> str:
    text = instruction_prompt or ""
    anchor = re.search(r"starting with\s*:\s*", text, flags=re.IGNORECASE)
    region = text[anchor.end():] if anchor else text
    fence_matches = list(re.finditer(r"```(?:python)?\s*\n", region, flags=re.IGNORECASE))
    if not fence_matches:
        return ""
    start = fence_matches[-1].end()
    remainder = region[start:]
    close_match = re.search(r"\n`{2,3}\s*(?:\n|$)", remainder)
    block = remainder[:close_match.start()] if close_match else remainder
    return block.strip("\n")


def _extract_starter_contract(instruction_prompt: str, fallback_code: str = "") -> _StarterContract:
    contract = _StarterContract()
    raw_block = _extract_starter_block(instruction_prompt)

    tree = None
    if raw_block:
        candidates = [raw_block]
        stripped = raw_block.rstrip()
        if stripped.endswith(":"):
            candidates.append(stripped + "\n    pass\n")
        for cand in candidates:
            try:
                tree = ast.parse(cand)
                break
            except SyntaxError:
                continue

    if tree is not None:
        top_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    stmt = f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else "")
                    contract.starter_imports[bound] = stmt
            elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    mod = node.module or ""
                    stmt = f"from {mod} import {alias.name}" + (
                        f" as {alias.asname}" if alias.asname else ""
                    )
                    contract.starter_imports[bound] = stmt
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and not target.id.startswith("__"):
                        if target.id not in contract.starter_constants:
                            contract.starter_constants.append(target.id)
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and not node.target.id.startswith("__"):
                    if node.target.id not in contract.starter_constants:
                        contract.starter_constants.append(node.target.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                top_funcs.append(node)

        if top_funcs:
            fn = top_funcs[-1]
            contract.func_name = fn.name
            contract.pos_args = [a.arg for a in (fn.args.posonlyargs + fn.args.args)]
            contract.kwonly_args = [a.arg for a in fn.args.kwonlyargs]
            contract.has_vararg = fn.args.vararg is not None
            contract.has_kwarg = fn.args.kwarg is not None
            return contract

    fn_matches = re.findall(
        r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(",
        instruction_prompt or "",
        flags=re.MULTILINE,
    )
    if fn_matches:
        contract.func_name = fn_matches[-1]
    elif fallback_code:
        try:
            ftree = ast.parse(fallback_code)
            funcs = [
                n.name
                for n in ftree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if "task_func" in funcs:
                contract.func_name = "task_func"
            elif funcs:
                contract.func_name = funcs[-1]
        except SyntaxError:
            pass

    if raw_block and not contract.starter_imports:
        for line in raw_block.splitlines():
            s = line.strip()
            if s.startswith(("import ", "from ")):
                try:
                    ltree = ast.parse(s)
                    for node in ltree.body:
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                bound = alias.asname or alias.name.split(".")[0]
                                contract.starter_imports[bound] = s
                        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                            for alias in node.names:
                                if alias.name != "*":
                                    bound = alias.asname or alias.name
                                    contract.starter_imports[bound] = s
                except SyntaxError:
                    continue

    return contract


def _collect_bound_names(node: ast.AST) -> set[str]:
    bound: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            bound.add(child.id)
        elif isinstance(child, ast.arg):
            bound.add(child.arg)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(child.name)
            for tp in getattr(child, "type_params", ()):
                tp_name = getattr(tp, "name", None)
                if tp_name:
                    bound.add(tp_name)
        elif isinstance(child, ast.Import):
            for alias in child.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(child, ast.ImportFrom):
            for alias in child.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(child, ast.ExceptHandler) and child.name:
            bound.add(child.name)
        elif isinstance(child, (ast.Global, ast.Nonlocal)):
            bound.update(child.names)
        elif hasattr(ast, "MatchAs") and isinstance(child, ast.MatchAs) and child.name:
            bound.add(child.name)
        elif hasattr(ast, "MatchStar") and isinstance(child, ast.MatchStar) and child.name:
            bound.add(child.name)
        elif hasattr(ast, "MatchMapping") and isinstance(child, ast.MatchMapping) and child.rest:
            bound.add(child.rest)
    return bound


def _collect_load_names_skip_annotations(node: ast.AST) -> set[str]:
    loads: set[str] = set()

    def _visit(n: ast.AST) -> None:
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.arg)):
            return
        if isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Load):
                loads.add(n.id)
            return
        if isinstance(n, ast.AnnAssign):
            if n.value is not None:
                _visit(n.value)
            if not isinstance(n.target, ast.Name):
                _visit(n.target)
            return
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in n.decorator_list:
                _visit(dec)
            for d in n.args.defaults:
                _visit(d)
            for d in n.args.kw_defaults:
                if d is not None:
                    _visit(d)
            for stmt in n.body:
                _visit(stmt)
            return
        for child in ast.iter_child_nodes(n):
            _visit(child)

    _visit(node)
    return loads


def _find_undefined_names(tree: ast.Module) -> list[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            return []

    module_bound = set(_BUILTIN_NAMES)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            module_bound.add(node.name)
        else:
            module_bound.update(_collect_bound_names(node))

    undefined: set[str] = set()

    def _check_scope(scope_node: ast.AST, visible: set[str]) -> None:
        local_bound = set(visible) | _collect_bound_names(scope_node)
        if isinstance(scope_node, ast.Module):
            for stmt in scope_node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    _check_scope(stmt, local_bound)
                else:
                    for name in _collect_load_names_skip_annotations(stmt):
                        if name not in local_bound:
                            undefined.add(name)
        else:
            for name in _collect_load_names_skip_annotations(scope_node):
                if name not in local_bound:
                    undefined.add(name)

    _check_scope(tree, module_bound)
    return sorted(undefined)


def _find_unused_and_guard_only_parameters(
    target_fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[list[str], list[str]]:
    params = [
        a.arg
        for a in (target_fn.args.posonlyargs + target_fn.args.args + target_fn.args.kwonlyargs)
        if a.arg not in ("self", "cls") and not a.arg.startswith("_")
    ]
    if not params:
        return [], []

    body_loads: set[str] = set()
    non_guard_loads: set[str] = set()
    calls_locals = False

    def _is_raise_guard(stmt: ast.stmt) -> bool:
        if isinstance(stmt, ast.Assert):
            return True
        if isinstance(stmt, ast.If) and not stmt.orelse and stmt.body:
            return all(isinstance(s, ast.Raise) for s in stmt.body)
        return False

    for stmt in target_fn.body:
        stmt_loads = _collect_load_names_skip_annotations(stmt)
        body_loads.update(stmt_loads)
        if not _is_raise_guard(stmt):
            non_guard_loads.update(stmt_loads)
        for sub in ast.walk(stmt):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id in ("locals", "vars")
            ):
                calls_locals = True

    if calls_locals:
        return [], []

    unused = [p for p in params if p not in body_loads]
    guard_only = [p for p in params if p in body_loads and p not in non_guard_loads]
    return unused, guard_only


def _is_broad_exception_type(exc_type: ast.expr | None) -> bool:
    if exc_type is None:
        return True
    if isinstance(exc_type, ast.Name) and exc_type.id in ("Exception", "BaseException"):
        return True
    if isinstance(exc_type, ast.Tuple):
        return any(
            isinstance(elt, ast.Name) and elt.id in ("Exception", "BaseException")
            for elt in exc_type.elts
        )
    return False


def _is_cleanup_try_body(body: list[ast.stmt]) -> bool:
    if len(body) != 1 or not isinstance(body[0], ast.Expr):
        return False
    call = body[0].value
    if not isinstance(call, ast.Call):
        return False
    return isinstance(call.func, ast.Attribute) and call.func.attr in _CLEANUP_CALL_ATTRS


def _find_broad_silent_excepts(target_fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    notes: list[str] = []
    for node in ast.walk(target_fn):
        if not isinstance(node, ast.Try) or _is_cleanup_try_body(node.body):
            continue
        for handler in node.handlers:
            if not _is_broad_exception_type(handler.type):
                continue
            has_raise = any(isinstance(sub, ast.Raise) for sub in ast.walk(handler))
            if not has_raise:
                notes.append(
                    f"Line {handler.lineno}: Broad `except Exception`/bare `except` silently suppresses errors "
                    "without re-raising; verify it is not hiding a bug or unhandled valid input."
                )
    return notes


def _analyze_solution_static(
    code: str,
    contract: _StarterContract,
    instruction_prompt: str,
) -> _StaticReport:
    report = _StaticReport()

    if not code or not code.strip():
        report.hard_errors.append("Empty solution code.")
        return report

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        report.hard_errors.append(f"SyntaxError: {exc}")
        return report

    target_fn = None
    top_defined: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_defined.add(node.name)
            if node.name == contract.func_name:
                target_fn = node
        elif isinstance(node, ast.ClassDef):
            top_defined.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    top_defined.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top_defined.add(node.target.id)

    if target_fn is None:
        report.hard_errors.append(f"Missing expected top-level function '{contract.func_name}'.")
    else:
        if contract.pos_args or contract.kwonly_args:
            sol_pos = [a.arg for a in (target_fn.args.posonlyargs + target_fn.args.args)]
            sol_kwonly = [a.arg for a in target_fn.args.kwonlyargs]
            sol_has_kwarg = target_fn.args.kwarg is not None
            sol_required_pos = len(sol_pos) - len(target_fn.args.defaults)
            if not contract.has_vararg and sol_required_pos > len(contract.pos_args):
                report.hard_errors.append(
                    f"Function '{contract.func_name}' requires {sol_required_pos} positional "
                    f"arguments, but starter signature has {len(contract.pos_args)} ({contract.pos_args})."
                )
            if not sol_has_kwarg:
                actual_named = set(sol_pos + sol_kwonly)
                missing_params = [
                    p for p in (contract.pos_args + contract.kwonly_args) if p not in actual_named
                ]
                if missing_params:
                    report.hard_errors.append(
                        f"Function '{contract.func_name}' is missing starter parameter(s): "
                        f"{', '.join(missing_params)}."
                    )

        unused_params, guard_only_params = _find_unused_and_guard_only_parameters(target_fn)
        report.unused_params = unused_params
        report.guard_only_params = guard_only_params
        report.broad_except_notes = _find_broad_silent_excepts(target_fn)

    for const_name in contract.starter_constants:
        if const_name not in top_defined:
            report.hard_errors.append(f"Missing starter constant '{const_name}'.")

    prompt_text = instruction_prompt or ""
    leaked_mocks = sorted(
        {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
            and node.id in _MOCK_ARTIFACT_NAMES
            and node.id not in prompt_text
        }
    )
    if leaked_mocks:
        report.hard_errors.append(
            f"Solution references test/mock artifact(s) not in specification: "
            f"{', '.join(leaked_mocks)}."
        )

    undef = _find_undefined_names(tree)
    if undef:
        report.hard_errors.append(f"Potentially undefined symbol(s): {', '.join(undef[:8])}.")

    all_loads: set[str] = set()
    fn_loads: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                all_loads.add(sub.id)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    fn_loads.add(sub.id)

    for sym, stmt in contract.starter_imports.items():
        if sym not in all_loads:
            report.starter_clues.append(f"Unused starter import `{sym}` (from `{stmt}`).")
    for const_name in contract.starter_constants:
        if const_name in top_defined and const_name not in fn_loads:
            report.starter_clues.append(f"Unused starter constant `{const_name}`.")

    return report


def _blank_main_and_extract_future(code: str) -> tuple[list[str], str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], code

    lines = code.splitlines()
    future_lines: list[str] = []
    blank_ranges: list[tuple[int, int]] = []

    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            start = node.lineno - 1
            end = getattr(node, "end_lineno", node.lineno)
            future_lines.append("\n".join(lines[start:end]))
            blank_ranges.append((start, end))
        elif _is_main_guard(node):
            start = node.lineno - 1
            end = getattr(node, "end_lineno", node.lineno)
            blank_ranges.append((start, end))

    for start, end in blank_ranges:
        for idx in range(start, min(end, len(lines))):
            lines[idx] = ""

    return future_lines, "\n".join(lines)


def _sanitize_and_validate_tests(test_code: str, func_name: str) -> tuple[bool, str, str]:
    if not test_code or not test_code.strip():
        return False, "", "Empty test code"
    try:
        tree = ast.parse(test_code)
    except SyntaxError as exc:
        return False, "", f"Test syntax error: {exc}"

    cleaned_body: list[ast.stmt] = []
    for node in tree.body:
        if _is_main_guard(node):
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            continue
        if isinstance(node, ast.ImportFrom):
            if any(alias.name == func_name for alias in node.names):
                continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Attribute) and fn.attr in ("main", "exit", "_exit"):
                continue
            if isinstance(fn, ast.Name) and fn.id in ("main", "exit", "quit"):
                continue
        cleaned_body.append(node)

    tree.body = cleaned_body

    references_target = False
    test_count = 0
    assertion_count = 0

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            is_tc = any(
                (isinstance(b, ast.Name) and "TestCase" in b.id)
                or (isinstance(b, ast.Attribute) and "TestCase" in b.attr)
                for b in node.bases
            )
            if is_tc:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name.startswith("test_"):
                        test_count += 1
        elif isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            test_count += 1

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "_exit":
                return False, "", "Tests must not call os._exit"
        if isinstance(node, ast.Name) and node.id == func_name:
            references_target = True
        elif isinstance(node, ast.Attribute) and node.attr == func_name:
            references_target = True

        if isinstance(node, ast.Assert):
            assertion_count += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and (fn.attr.startswith("assert") or fn.attr == "fail"):
                assertion_count += 1
            elif isinstance(fn, ast.Name) and fn.id.startswith("assert"):
                assertion_count += 1

    if not references_target:
        return False, "", f"Tests do not reference target function '{func_name}'"
    if test_count < 1:
        return False, "", "No test methods or test_* functions found"
    if assertion_count < 2:
        return False, "", f"Insufficient assertions ({assertion_count})"

    try:
        cleaned_code = ast.unparse(tree)
    except Exception as exc:
        return False, "", f"Failed to unparse sanitized tests: {exc}"

    return True, cleaned_code, ""


def _build_standalone_script(solution_code: str) -> str:
    sol_futures, sol_body = _blank_main_and_extract_future(solution_code)
    parts: list[str] = []
    if sol_futures:
        parts.append("\n".join(dict.fromkeys(sol_futures)))
    parts.append('import os as _h_os\n_h_os.environ.setdefault("MPLBACKEND", "Agg")\n')
    parts.append(sol_body)
    return "\n".join(parts)


def _build_test_script(solution_code: str, test_code: str) -> str:
    sol_futures, sol_body = _blank_main_and_extract_future(solution_code)
    test_futures, test_body = _blank_main_and_extract_future(test_code)
    all_futures = list(dict.fromkeys(sol_futures + test_futures))

    parts: list[str] = []
    if all_futures:
        parts.append("\n".join(all_futures))
    parts.append('import os as _h_os\n_h_os.environ.setdefault("MPLBACKEND", "Agg")\n')
    parts.append(sol_body)
    parts.append("\n# --- INDEPENDENT SPECIFICATION TESTS ---\n")
    parts.append(test_body)
    parts.append(_TEST_RUNNER_EPILOGUE)
    return "\n".join(parts)


def _parse_name_list(text: str, prefix: str) -> set[str]:
    matches = re.findall(rf"^{prefix}:\s*(.*)$", text or "", flags=re.MULTILINE)
    if not matches:
        return set()
    raw = matches[-1].strip()
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def _parse_test_outcome(error_text: str) -> _TestOutcome:
    out = _TestOutcome(raw_output=error_text or "")
    matches = re.findall(
        r"TEST_SUMMARY:\s*ran=(\d+)\s+passed=(\d+)\s+failed=(\d+)\s+errors=(\d+)",
        error_text or "",
    )
    if matches:
        ran, passed, failed, errors = (int(x) for x in matches[-1])
        if ran > 0:
            out.ran_ok = True
            out.ran = ran
            out.passed = passed
            out.failed = failed
            out.errors = errors
            out.passed_tests = _parse_name_list(error_text, "PASS_TESTS")
            out.failed_tests = _parse_name_list(error_text, "FAIL_TESTS")
            out.error_tests = _parse_name_list(error_text, "ERROR_TESTS")
    return out


def _summarize_delta(base: _TestOutcome, cand: _TestOutcome) -> str:
    if not cand.ran_ok:
        return "Previous repair attempt crashed before test completion; rolled back to prior best solution."
    newly_passed = sorted(cand.passed_tests - base.passed_tests)
    regressed = sorted(base.passed_tests - cand.passed_tests)
    still_bad = sorted((cand.error_tests & base.error_tests) | (cand.failed_tests & base.failed_tests))

    notes: list[str] = []
    if newly_passed:
        notes.append(f"Fixed test(s): {', '.join(newly_passed)}.")
    if regressed:
        notes.append(
            f"REGRESSED previously passing test(s): {', '.join(regressed)} "
            "(rolled back to preserve passing behavior)."
        )
    if cand.errors > base.errors:
        notes.append(
            f"Introduced new runtime error(s) (errors {base.errors} -> {cand.errors}; rolled back)."
        )
    if not newly_passed and not regressed and still_bad:
        notes.append(
            f"Did not resolve persistent failure(s) ({', '.join(still_bad)}). "
            "Re-examine the core specification assumption instead of repeating the same edit."
        )
    return " ".join(notes) if notes else "Previous repair attempt still failed tests."


def _parse_verdict(raw_text: str) -> str:
    for line in (raw_text or "").splitlines()[:12]:
        cleaned = line.replace("*", "").replace("#", "").replace("`", "").strip()
        match = re.search(
            r"VERDICT\s*:\s*(TEST_BUG|FIX_SOLUTION)\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).upper()
    return "FIX_SOLUTION"


class StaticContractGatedRepairHarness(AgenticHarness):
    """High-precision static AST contract gating with blind verification and rollback-guarded ledger repair."""

    MAX_CALLS = 4

    def _get_api_docs(self, row: DataSetRow) -> str:
        libs = parse_libs_field(row.libs)
        if not libs:
            return ""
        try:
            docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
            return _truncate_text(docs, 2200) if docs else ""
        except Exception:
            return ""

    def _draft_prompt(self, instruction_prompt: str, api_docs: str) -> str:
        api_section = ""
        if api_docs:
            api_section = (
                "\nInstalled library API reference (use signatures compatible with this environment):\n"
                f"{api_docs}\n"
            )
        return (
            "Write a complete, self-contained Python solution (with all required imports) for the task below.\n"
            "Before coding, carefully check:\n"
            "1. Keep the exact starter imports, constants, and function signature. Ensure every parameter in the "
            "starter signature plays its intended computational role, and inspect every starter import and constant "
            "as a concrete clue to expected input types and intended behavior.\n"
            "2. Satisfy every explicit requirement literally: return types, tuple order, exact column/key/title/label "
            "names, filtering semantics, explicitly specified exceptions, and any doctest examples.\n"
            "3. Handle boundary cases and flexible input formats cleanly when not fixed by the specification "
            "(e.g., empty or minimal inputs, scalar vs sequence values, non-ISO date/string formats, local paths vs "
            "file:// URIs when local files are mentioned).\n"
            "4. Stay strictly faithful to the specification: do NOT add unrequested transformations (such as extra "
            "rounding or stripping), do NOT hardcode unrequested library parameters when defaults suffice, do NOT add "
            "undocumented status/attribute checks on external or mocked objects, do NOT invent silent fallbacks that "
            "suppress natural exceptions (such as KeyError on missing required columns), and do NOT use broad silent "
            "`except Exception` blocks unless explicitly required.\n"
            "5. Use only APIs compatible with the installed library versions.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task:\n{instruction_prompt}\n"
        )

    def _test_prompt(self, instruction_prompt: str, func_name: str, api_docs: str) -> str:
        api_section = ""
        if api_docs:
            api_section = (
                "\nInstalled library API reference (for valid imports/signatures in tests):\n"
                f"{_truncate_text(api_docs, 1000)}\n"
            )
        return (
            f"Write a concise `unittest.TestCase` test suite to independently verify `{func_name}` "
            "against ONLY the task specification and starter code below.\n"
            "Requirements:\n"
            "1. First inspect every starter import, constant, and function parameter carefully to infer exact "
            "expected input types and calling conventions.\n"
            "2. Write 4 to 5 focused `test_*` methods covering:\n"
            "   - Normal inputs (including any doctest example from the prompt verbatim if provided).\n"
            "   - Explicit return types, shapes/counts, exact required names/labels/values, and exact computation "
            "or filtering rules (do not assume unrequested rounding).\n"
            "   - Boundary cases (e.g., empty inputs, single items, non-canonical valid input formats implied by the "
            "wording) and explicitly specified exceptions.\n"
            f"3. Assume `{func_name}` is already defined in globals. Do NOT redefine or import `{func_name}`.\n"
            "4. Do NOT call `unittest.main()` or `sys.exit()`.\n"
            "5. Never make real network requests: mock external/network calls with `unittest.mock.patch` "
            "(keep mocks minimal and realistic, without asserting unrequested optional kwargs), use "
            "`tempfile.TemporaryDirectory()` for files, and keep inputs small and fast.\n"
            "6. Assert ONLY requirements explicitly stated or directly implied by the specification and starter code. "
            "Do NOT assert undocumented exact error message text, undocumented plot styling, or unseeded random values.\n"
            "Return ONLY one ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n"
        )

    def _contract_repair_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        error_text: str,
        diagnostic_notes: list[str],
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        notes_section = ""
        if diagnostic_notes:
            notes_section = (
                "\nStatic Contract Notes:\n"
                + "\n".join(f"- {n}" for n in diagnostic_notes)
                + "\n"
            )
        return (
            "The Python solution below failed static contract verification or standalone execution.\n"
            "Carefully re-read the task specification and starter signature, fix every reported defect, and ensure "
            "every parameter, starter constant, and requirement is implemented faithfully.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}"
            f"{notes_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Error Output:\n```\n{_truncate_text(error_text, 2000)}\n```\n"
        )

    def _diagnostic_repair_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        test_code: str,
        outcome: _TestOutcome,
        diagnostic_notes: list[str],
        prior_attempt_note: str = "",
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""

        ledger_lines: list[str] = [f"Failure Classification: {outcome.failure_class}"]
        if outcome.passed_tests:
            ledger_lines.append(
                f"- PASSING tests (MUST preserve, do NOT break): {', '.join(sorted(outcome.passed_tests))}"
            )
        if outcome.error_tests:
            ledger_lines.append(
                f"- CRASHING tests (runtime exceptions): {', '.join(sorted(outcome.error_tests))}"
            )
        if outcome.failed_tests:
            ledger_lines.append(
                f"- ASSERTION-MISMATCH tests: {', '.join(sorted(outcome.failed_tests))}"
            )
        if prior_attempt_note:
            ledger_lines.append(f"- Prior Repair Feedback: {prior_attempt_note}")
        ledger_block = "\n".join(ledger_lines)

        notes_section = ""
        if diagnostic_notes:
            notes_section = (
                "\nStatic Diagnostic Notes (check whether any unused starter symbol, guard-only parameter, "
                "or broad silent `except` exposes a misunderstood contract or hidden bug):\n"
                + "\n".join(f"- {n}" for n in diagnostic_notes)
                + "\n"
            )

        return (
            "An independently generated test suite failed when run against the current Python solution.\n"
            "Treat the test suite as potentially flawed, but do NOT dismiss genuine solution defects.\n\n"
            f"Verification Ledger:\n{ledger_block}\n\n"
            "Carefully re-read the task specification word-for-word and inspect the traceback:\n"
            "- Choose `VERDICT: FIX_SOLUTION` and output the complete corrected solution whenever the solution has "
            "a genuine bug, crash, API mismatch, unhandled boundary/input format, missed requirement, unused or "
            "guard-only parameter, unrequested transformation (such as extra rounding or hardcoded optional params), "
            "broad silent `except Exception` hiding errors, or overly rigid check on external/mocked objects. "
            "Preserve all currently passing tests.\n"
            "- Choose `VERDICT: TEST_BUG` and return the original solution unchanged ONLY when the solution strictly "
            "satisfies the specification and every remaining failure is caused solely by a broken test import/setup "
            "or an undocumented assumption in the test suite.\n"
            "Never insert test-only mock checks (such as `MagicMock` or `Mock`) into the solution.\n"
            "Format your response as:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n"
            "Brief one-sentence root-cause reason.\n"
            "```python\n<complete self-contained solution>\n```\n"
            f"{api_section}"
            f"{notes_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Independent Test Suite:\n```python\n{_truncate_text(test_code, 2800)}\n```\n\n"
            f"Execution Error Output:\n```\n{_truncate_text(outcome.raw_output, 2200)}\n```\n"
        )

    def _check_static_and_standalone(
        self,
        code: str,
        contract: _StarterContract,
        instruction_prompt: str,
        enforce_param_usage: bool = False,
    ) -> tuple[bool, str, _StaticReport]:
        report = _analyze_solution_static(code, contract, instruction_prompt)
        errors = list(report.hard_errors)
        if enforce_param_usage:
            if report.unused_params:
                errors.append(
                    f"Parameter(s) declared in '{contract.func_name}' are never used in the function body: "
                    f"{', '.join(report.unused_params)}."
                )
            if report.guard_only_params:
                errors.append(
                    f"Parameter(s) declared in '{contract.func_name}' are only checked in validation guards "
                    f"and never used in computation: {', '.join(report.guard_only_params)}."
                )
        if errors:
            return False, "StaticCheckError:\n- " + "\n- ".join(errors), report

        ok, err = run_python_sandbox(_build_standalone_script(code), timeout_sec=10)
        return ok, err, report

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="StaticContractGatedRepairHarness",
        )
        api_docs = self._get_api_docs(row)
        contract = _extract_starter_contract(row.instruction_prompt)
        calls_used = 0

        # Call 1: Spec-faithful, API-informed initial draft
        raw_draft = client.generate(
            self._draft_prompt(row.instruction_prompt, api_docs),
            usage=trace.usage,
        )
        calls_used += 1
        best_sol = _extract_code_safe(raw_draft)
        contract = _extract_starter_contract(row.instruction_prompt, best_sol)

        # Deterministic static AST contract + standalone execution gate
        best_ok, static_err, best_report = self._check_static_and_standalone(
            best_sol, contract, row.instruction_prompt, enforce_param_usage=True
        )
        if not best_ok:
            trace.error_history.append(f"[call1_contract_standalone] {static_err[:500]}")
            if calls_used < self.MAX_CALLS:
                raw_fix = client.generate(
                    self._contract_repair_prompt(
                        row.instruction_prompt,
                        api_docs,
                        best_sol,
                        static_err,
                        best_report.diagnostic_notes,
                    ),
                    usage=trace.usage,
                )
                calls_used += 1
                if raw_fix:
                    cand = _extract_code_safe(raw_fix)
                    cand_ok, cand_err, cand_report = self._check_static_and_standalone(
                        cand, contract, row.instruction_prompt, enforce_param_usage=False
                    )
                    prev_hard_ok, _, _ = self._check_static_and_standalone(
                        best_sol, contract, row.instruction_prompt, enforce_param_usage=False
                    )
                    if cand_ok:
                        if (not prev_hard_ok) or (
                            cand_report.param_issue_count < best_report.param_issue_count
                        ):
                            best_sol = cand
                            best_report = cand_report
                        best_ok = True
                    else:
                        trace.error_history.append(f"[call2_contract_standalone] {cand_err[:500]}")
                        if prev_hard_ok:
                            best_ok = True
                        elif _is_valid_python(cand) and not _is_valid_python(best_sol):
                            best_sol = cand
                            best_report = cand_report

        # Call 2 (or 3): Blind independent specification tests (never shown the draft)
        test_code = ""
        if best_ok and calls_used < self.MAX_CALLS:
            raw_tests = client.generate(
                self._test_prompt(row.instruction_prompt, contract.func_name, api_docs),
                usage=trace.usage,
            )
            calls_used += 1
            if raw_tests:
                extracted_tests = _extract_code_safe(raw_tests)
                tests_valid, cleaned_tests, test_reason = _sanitize_and_validate_tests(
                    extracted_tests, contract.func_name
                )
                if tests_valid:
                    test_code = cleaned_tests
                else:
                    trace.error_history.append(f"[call{calls_used}_invalid_tests] {test_reason}")

        # Verify solution; stop immediately if all independent tests pass
        if best_ok and test_code:
            passed, err = run_python_sandbox(
                _build_test_script(best_sol, test_code),
                timeout_sec=15,
            )

            if not passed:
                trace.error_history.append(f"[verify_initial] {err[:600]}")
                best_outcome = _parse_test_outcome(err)
                current_sol = best_sol
                current_outcome = best_outcome
                current_report = best_report
                prior_note = ""

                while calls_used < self.MAX_CALLS:
                    raw_repair = client.generate(
                        self._diagnostic_repair_prompt(
                            row.instruction_prompt,
                            api_docs,
                            current_sol,
                            test_code,
                            current_outcome,
                            current_report.diagnostic_notes,
                            prior_attempt_note=prior_note,
                        ),
                        usage=trace.usage,
                    )
                    calls_used += 1
                    if not raw_repair:
                        break
                    verdict = _parse_verdict(raw_repair)
                    cand_sol = _extract_code_safe(raw_repair)

                    if verdict == "TEST_BUG":
                        if not _is_valid_python(cand_sol) or cand_sol.strip() == best_sol.strip():
                            break

                    cand_ok, cand_static_err, cand_report = self._check_static_and_standalone(
                        cand_sol, contract, row.instruction_prompt, enforce_param_usage=False
                    )
                    if not cand_ok:
                        trace.error_history.append(
                            f"[call{calls_used}_static_standalone] {cand_static_err[:500]}"
                        )
                        current_sol = best_sol
                        current_outcome = best_outcome
                        current_report = best_report
                        prior_note = (
                            "Previous repair attempt failed static/standalone verification "
                            f"({cand_static_err[:220]}). Rolled back to clean baseline."
                        )
                        continue

                    cand_passed, cand_err = run_python_sandbox(
                        _build_test_script(cand_sol, test_code),
                        timeout_sec=15,
                    )
                    if cand_passed:
                        best_sol = cand_sol
                        break

                    trace.error_history.append(f"[call{calls_used}_test_fail] {cand_err[:600]}")
                    cand_outcome = _parse_test_outcome(cand_err)
                    delta_note = _summarize_delta(best_outcome, cand_outcome)

                    regressed_tests = best_outcome.passed_tests - cand_outcome.passed_tests
                    strictly_improved = (
                        cand_outcome.score > best_outcome.score
                        and cand_outcome.errors <= best_outcome.errors
                    )

                    if strictly_improved:
                        best_sol = cand_sol
                        best_outcome = cand_outcome
                        best_report = cand_report
                        current_sol = cand_sol
                        current_outcome = cand_outcome
                        current_report = cand_report
                        prior_note = delta_note
                    else:
                        if regressed_tests or cand_outcome.errors > best_outcome.errors or not cand_outcome.ran_ok:
                            current_sol = best_sol
                            current_outcome = best_outcome
                            current_report = best_report
                        else:
                            current_sol = cand_sol
                            current_outcome = cand_outcome
                            current_report = cand_report
                        prior_note = delta_note

                    if verdict == "TEST_BUG":
                        break

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace