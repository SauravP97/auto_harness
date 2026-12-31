import ast
from dataclasses import dataclass, field
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


_MOCK_ARTIFACT_NAMES = {"MagicMock", "Mock", "AsyncMock", "NonCallableMock"}

_TEST_RUNNER_EPILOGUE = r'''
import os as _r_os
import sys as _r_sys
import tempfile as _r_tempfile
import traceback as _r_tb
import unittest as _r_ut


class _StrictResult(_r_ut.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_names = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_names.append(getattr(test, "_testMethodName", str(test)))


def _tname(_t):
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
                _res = _r_ut.TextTestRunner(
                    stream=_r_sys.stderr,
                    verbosity=0,
                    resultclass=_StrictResult,
                ).run(_suite)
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
                        _parts.append(f"=== ERROR {_tname(_t)} ===\n{_tb[-1100:]}")
                    for _t, _tb in _res.failures[:4]:
                        _parts.append(f"=== FAIL {_tname(_t)} ===\n{_tb[-1100:]}")
                    _fail_names = [_tname(_t) for _t, _ in _res.failures]
                    _err_names = [_tname(_t) for _t, _ in _res.errors]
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
                _pass_names, _fail_names, _err_names, _parts = [], [], [], []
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
                    _r_sys.stderr.write("\n".join(_parts[:5]) + "\n")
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
        return (1, -(self.failed + self.errors), -self.errors, self.passed)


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


def _extract_starter_symbols(instruction_prompt: str) -> tuple[dict[str, str], list[str]]:
    starter_imports: dict[str, str] = {}
    starter_constants: list[str] = []
    raw_block = _extract_starter_block(instruction_prompt)
    if not raw_block:
        return starter_imports, starter_constants

    tree = None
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

    if tree is None:
        return starter_imports, starter_constants

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                stmt = f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else "")
                starter_imports[bound] = stmt
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                mod = node.module or ""
                stmt = f"from {mod} import {alias.name}" + (
                    f" as {alias.asname}" if alias.asname else ""
                )
                starter_imports[bound] = stmt
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("__"):
                    if target.id not in starter_constants:
                        starter_constants.append(target.id)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and not node.target.id.startswith("__"):
                if node.target.id not in starter_constants:
                    starter_constants.append(node.target.id)

    return starter_imports, starter_constants


def _extract_target_func_name(instruction_prompt: str, solution_code: str = "") -> str:
    matches = re.findall(
        r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(",
        instruction_prompt or "",
        flags=re.MULTILINE,
    )
    if matches:
        return matches[-1]
    if solution_code:
        try:
            tree = ast.parse(solution_code)
            top_funcs = [
                n.name
                for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if "task_func" in top_funcs:
                return "task_func"
            if top_funcs:
                return top_funcs[-1]
        except SyntaxError:
            pass
    return "task_func"


def _is_broad_handler_type(exc_type: ast.AST | None) -> bool:
    if exc_type is None:
        return True
    if isinstance(exc_type, ast.Name) and exc_type.id in ("Exception", "BaseException"):
        return True
    if isinstance(exc_type, ast.Tuple):
        return any(_is_broad_handler_type(elt) for elt in exc_type.elts)
    return False


def _find_diagnostic_clues(
    code: str,
    starter_imports: dict[str, str],
    starter_constants: list[str],
    func_name: str,
) -> list[str]:
    """Surface non-destructive AST clues (unused symbols/params and silent broad excepts) during repair."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    all_loads: set[str] = set()
    fn_loads: set[str] = set()
    target_fn = None
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                all_loads.add(sub.id)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
                target_fn = node
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    fn_loads.add(sub.id)

    clues: list[str] = []

    if target_fn is not None:
        params = [
            a.arg
            for a in (target_fn.args.posonlyargs + target_fn.args.args + target_fn.args.kwonlyargs)
            if a.arg not in ("self", "cls") and not a.arg.startswith("_")
        ]
        body_loads: set[str] = set()
        uses_locals = False
        for stmt in target_fn.body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    body_loads.add(sub.id)
                elif (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id in ("locals", "vars")
                ):
                    uses_locals = True
        if not uses_locals:
            for p in params:
                if p not in body_loads:
                    clues.append(
                        f"Unused parameter `{p}` in `{func_name}` (verify its role in the specification)."
                    )

        silent_except_lines: list[int] = []
        for sub in ast.walk(target_fn):
            if isinstance(sub, ast.ExceptHandler) and _is_broad_handler_type(sub.type):
                has_raise = any(isinstance(n, ast.Raise) for n in ast.walk(sub))
                if not has_raise:
                    silent_except_lines.append(getattr(sub, "lineno", 0))
        if silent_except_lines:
            lines_str = ", ".join(str(ln) for ln in sorted(set(silent_except_lines))[:4])
            clues.append(
                f"Broad silent `except` block (line(s) {lines_str}) does not re-raise; "
                "check whether it is masking a real error or returning a wrong fallback value."
            )

    for sym, stmt in starter_imports.items():
        if sym not in all_loads:
            clues.append(f"Unused starter import `{sym}` (from `{stmt}`).")
    for const in starter_constants:
        if const not in fn_loads:
            clues.append(f"Unused starter constant `{const}`.")
    return clues


def _defines_required_symbols(
    code: str,
    func_name: str,
    starter_constants: list[str],
) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]

    top_defined: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_defined.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    top_defined.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top_defined.add(node.target.id)

    missing: list[str] = []
    if func_name and func_name not in top_defined:
        missing.append(f"Missing expected top-level definition '{func_name}'.")
    for const in starter_constants:
        if const not in top_defined:
            missing.append(f"Missing starter constant '{const}'.")
    return missing


def _has_leaked_mock_artifacts(code: str, instruction_prompt: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    prompt_text = instruction_prompt or ""
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _MOCK_ARTIFACT_NAMES:
            if node.id not in prompt_text:
                return True
    return False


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


def _parse_verdict(raw_text: str) -> str:
    lines = [line.strip() for line in (raw_text or "").splitlines() if line.strip()]
    for line in lines[:12]:
        cleaned = line.replace("*", "").replace("#", "").replace("`", "").strip()
        match = re.search(
            r"VERDICT\s*:\s*(TEST_BUG|FIX_SOLUTION)\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).upper()
    return "FIX_SOLUTION"


class StrictInterfaceVerifyHarness(AgenticHarness):
    """Spec-faithful drafting with strict-interface, input-diversity blind testing and evidence-grounded regression-safe repair."""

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
            "starter signature plays its intended role, and pay close attention to every starter import and constant—"
            "they are strong clues to expected input types and intended behavior.\n"
            "2. Satisfy every explicit requirement literally: return types, tuple order, exact column/key/title/label "
            "names, filtering semantics, explicitly specified exceptions, and any doctest examples.\n"
            "3. Handle boundary cases and input-format diversity cleanly whenever the specification leaves formats "
            "or types open (e.g., empty or single-element inputs, scalar vs sequence values, non-canonical date/string/"
            "path/URI representations, or non-numeric data when a behavior is qualified for numeric data).\n"
            "4. Stay strictly faithful to the specification: do NOT add unrequested transformations (such as extra "
            "rounding or stripping), do NOT call undocumented methods or require undocumented attributes/status checks "
            "on external or mocked objects, and do NOT hide or re-wrap errors with broad `except Exception` blocks "
            "unless explicitly required by the specification.\n"
            "5. Use only APIs compatible with the installed library versions.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task:\n{instruction_prompt}\n"
        )

    def _test_prompt(self, instruction_prompt: str, func_name: str) -> str:
        return (
            f"Write a concise `unittest.TestCase` test suite to independently verify `{func_name}` "
            "against ONLY the task specification and starter code below.\n"
            "Requirements:\n"
            "1. Write 4 to 5 focused `test_*` methods covering:\n"
            "   - Normal inputs (including any doctest example from the prompt verbatim if provided).\n"
            "   - Explicit return types, shapes/counts, exact required names/labels/values, and exact computation rules "
            "(without inventing unrequested rounding or formatting).\n"
            "   - Input-format diversity and boundaries implied by the specification: whenever the specification allows "
            "multiple input kinds or leaves formats/types open (e.g., non-canonical string/date/path/URI formats, "
            "scalar vs sequence values, non-numeric data when a clause is qualified for numeric data, or empty/minimal "
            "inputs), include focused tests for those valid variations as well as any explicitly specified exceptions.\n"
            f"2. Assume `{func_name}` is already defined in globals. Do NOT redefine or import `{func_name}`.\n"
            "3. Do NOT call `unittest.main()` or `sys.exit()`.\n"
            "4. Never make real network requests. When mocking external/network/service calls with `unittest.mock.patch`, "
            "return lightweight minimal-interface stubs (e.g., `types.SimpleNamespace` or a small dummy class exposing "
            "only the data attributes/methods directly implied by the specification) rather than permissive `MagicMock` "
            "objects, so unrequested method or attribute assumptions in the solution are surfaced. Do NOT assert "
            "unrequested optional keyword arguments on patched calls. Use `tempfile.TemporaryDirectory()` for files.\n"
            "5. Assert ONLY requirements explicitly stated or directly implied by the specification and starter code. "
            "Do NOT assert undocumented exact error message text, undocumented plot styling, or unseeded random values.\n"
            "Return ONLY one ```python ... ``` code block.\n\n"
            f"Task Specification:\n{instruction_prompt}\n"
        )

    def _standalone_repair_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        error_text: str,
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        return (
            "The Python solution below failed syntax, symbol, or import verification in the execution environment.\n"
            "Fix the error while strictly satisfying the task specification and starter signature.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Error Output:\n```\n{_truncate_text(error_text, 1800)}\n```\n"
        )

    def _diagnostic_repair_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        test_code: str,
        outcome: _TestOutcome,
        diagnostic_clues: list[str],
        prior_note: str = "",
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""

        ledger_lines: list[str] = []
        if outcome.passed_tests:
            ledger_lines.append(
                f"- Passing tests (preserve behavior): {', '.join(sorted(outcome.passed_tests))}"
            )
        if outcome.error_tests:
            ledger_lines.append(
                f"- Crashing tests (runtime errors): {', '.join(sorted(outcome.error_tests))}"
            )
        if outcome.failed_tests:
            ledger_lines.append(
                f"- Failing assertions: {', '.join(sorted(outcome.failed_tests))}"
            )
        if prior_note:
            ledger_lines.append(f"- Prior repair note: {prior_note}")
        ledger_section = (
            "\nTest Ledger:\n" + "\n".join(ledger_lines) + "\n" if ledger_lines else ""
        )

        clue_section = ""
        if diagnostic_clues:
            clue_section = (
                "\nStatic Diagnostic Clues (inspect carefully before blaming the test):\n"
                + "\n".join(f"- {c}" for c in diagnostic_clues)
                + "\n"
            )

        return (
            "An independently generated specification test suite failed against the current Python solution.\n"
            "Treat the test suite as potentially flawed, but do NOT dismiss genuine solution defects as `TEST_BUG`.\n"
            "Re-read the Task Specification word-for-word and trace the exact failing line:\n"
            "- Choose `VERDICT: FIX_SOLUTION` and output the complete corrected solution if the failure exposes a "
            "real solution defect: a crash on a valid input format or boundary case, an unrequested method/attribute "
            "check on a minimal external object, an unrequested transformation (such as extra rounding), a broad "
            "silent `except` masking an error, an API mismatch, an unused parameter/starter clue, or a missed spec clause.\n"
            "- Choose `VERDICT: TEST_BUG` and return the original solution unchanged ONLY if the solution already "
            "strictly obeys the specification AND the failure is caused solely by a demonstrable bug or undocumented "
            "assumption in the test suite (for example, a stub omitting an attribute or error behavior explicitly "
            "required by the spec, or asserting an undocumented literal).\n"
            "Never insert test-only mock checks (such as `MagicMock` or `Mock`) into the solution.\n"
            "Format your response as:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n"
            "Brief one-sentence root-cause reason grounded in the specification.\n"
            "```python\n<complete self-contained solution>\n```\n"
            f"{api_section}"
            f"{ledger_section}"
            f"{clue_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Independent Test Suite:\n```python\n{_truncate_text(test_code, 2800)}\n```\n\n"
            f"Execution Error Output:\n```\n{_truncate_text(outcome.raw_output, 2200)}\n```\n"
        )

    def _check_standalone(
        self,
        code: str,
        func_name: str,
        starter_constants: list[str],
        instruction_prompt: str,
    ) -> tuple[bool, str]:
        if not _is_valid_python(code):
            return False, "SyntaxError: generated code is empty or not valid Python."
        missing = _defines_required_symbols(code, func_name, starter_constants)
        if missing:
            return False, "\n".join(missing)
        if _has_leaked_mock_artifacts(code, instruction_prompt):
            return False, "Solution references test/mock artifacts not present in the specification."
        script = _build_standalone_script(code)
        return run_python_sandbox(script, timeout_sec=10)

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="StrictInterfaceVerifyHarness",
        )
        api_docs = self._get_api_docs(row)
        starter_imports, starter_constants = _extract_starter_symbols(row.instruction_prompt)
        func_name = _extract_target_func_name(row.instruction_prompt)
        calls_used = 0

        # Call 1: Spec-faithful, API-informed initial draft
        raw_draft = client.generate(
            self._draft_prompt(row.instruction_prompt, api_docs),
            usage=trace.usage,
        )
        calls_used += 1
        best_sol = _extract_code_safe(raw_draft)
        func_name = _extract_target_func_name(row.instruction_prompt, best_sol)

        best_ok, standalone_err = self._check_standalone(
            best_sol, func_name, starter_constants, row.instruction_prompt
        )
        if not best_ok:
            trace.error_history.append(f"[call1_standalone] {standalone_err[:500]}")
            if calls_used < self.MAX_CALLS:
                raw_fix = client.generate(
                    self._standalone_repair_prompt(
                        row.instruction_prompt, api_docs, best_sol, standalone_err
                    ),
                    usage=trace.usage,
                )
                calls_used += 1
                if raw_fix:
                    cand = _extract_code_safe(raw_fix)
                    cand_ok, cand_err = self._check_standalone(
                        cand, func_name, starter_constants, row.instruction_prompt
                    )
                    if cand_ok:
                        best_sol = cand
                        best_ok = True
                    else:
                        trace.error_history.append(f"[call2_standalone] {cand_err[:500]}")
                        if _is_valid_python(cand) and not _is_valid_python(best_sol):
                            best_sol = cand

        # Call 2 (or 3): Blind strict-interface, input-diversity specification test suite
        test_code = ""
        if best_ok and calls_used < self.MAX_CALLS:
            raw_tests = client.generate(
                self._test_prompt(row.instruction_prompt, func_name),
                usage=trace.usage,
            )
            calls_used += 1
            if raw_tests:
                extracted_tests = _extract_code_safe(raw_tests)
                tests_valid, cleaned_tests, test_reason = _sanitize_and_validate_tests(
                    extracted_tests, func_name
                )
                if tests_valid:
                    test_code = cleaned_tests
                else:
                    trace.error_history.append(f"[call{calls_used}_invalid_tests] {test_reason}")

        # Execute tests; preserve clean draft on pass or test-load error (ran=0), repair only on real failures
        if best_ok and test_code:
            passed, err = run_python_sandbox(
                _build_test_script(best_sol, test_code),
                timeout_sec=15,
            )
            if not passed:
                initial_outcome = _parse_test_outcome(err)
                if not initial_outcome.ran_ok:
                    # Test suite crashed before executing tests (e.g., bad test import); preserve clean draft
                    trace.error_history.append(f"[verify_test_load_error] {err[:600]}")
                else:
                    trace.error_history.append(f"[verify_initial] {err[:600]}")
                    best_outcome = initial_outcome
                    current_sol = best_sol
                    current_outcome = initial_outcome
                    prior_note = ""

                    while calls_used < self.MAX_CALLS:
                        clues = _find_diagnostic_clues(
                            current_sol, starter_imports, starter_constants, func_name
                        )
                        raw_repair = client.generate(
                            self._diagnostic_repair_prompt(
                                row.instruction_prompt,
                                api_docs,
                                current_sol,
                                test_code,
                                current_outcome,
                                clues,
                                prior_note=prior_note,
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

                        cand_ok, cand_standalone_err = self._check_standalone(
                            cand_sol, func_name, starter_constants, row.instruction_prompt
                        )
                        if not cand_ok:
                            trace.error_history.append(
                                f"[call{calls_used}_standalone] {cand_standalone_err[:500]}"
                            )
                            current_sol = best_sol
                            current_outcome = best_outcome
                            prior_note = (
                                "Previous repair failed standalone check "
                                f"({cand_standalone_err[:180]}); rolled back to prior clean solution."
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

                        regressed = best_outcome.passed_tests - cand_outcome.passed_tests
                        worsened = (not cand_outcome.ran_ok) or (
                            cand_outcome.errors > best_outcome.errors
                        )
                        strictly_better = (
                            cand_outcome.ran_ok
                            and not regressed
                            and cand_outcome.errors <= best_outcome.errors
                            and cand_outcome.score > best_outcome.score
                        )

                        if strictly_better:
                            best_sol = cand_sol
                            best_outcome = cand_outcome
                            current_sol = cand_sol
                            current_outcome = cand_outcome
                            prior_note = "Previous repair improved test results; fix remaining failures without regressing passing tests."
                        elif regressed or worsened:
                            current_sol = best_sol
                            current_outcome = best_outcome
                            prior_note = (
                                "Previous repair regressed passing tests or increased runtime errors; "
                                "rolled back to prior best solution."
                            )
                        else:
                            current_sol = cand_sol
                            current_outcome = cand_outcome
                            prior_note = (
                                "Previous repair did not improve total passing tests; reconsider your "
                                "underlying assumption about the specification."
                            )

                        if verdict == "TEST_BUG":
                            break

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace