import ast
from dataclasses import dataclass, field
import re
import sys
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


_MOCK_ARTIFACT_NAMES = {"MagicMock", "Mock", "AsyncMock", "NonCallableMock"}
_STDLIB_NAMES = getattr(sys, "stdlib_module_names", frozenset())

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
    attribution: str = ""
    raw_output: str = ""

    @property
    def score(self) -> tuple[int, int, int, int]:
        """Higher tuple is better: ran cleanly, fewest runtime errors, fewest total bad, most passed."""
        if not self.ran_ok or self.ran <= 0:
            return (0, -999999, -999999, 0)
        return (1, -self.errors, -(self.failed + self.errors), self.passed)

    @property
    def fingerprint(self) -> str:
        lines = [ln.strip() for ln in (self.raw_output or "").splitlines() if ln.strip()]
        exc_lines = [
            ln
            for ln in lines
            if any(
                tok in ln
                for tok in ("Error:", "Exception:", "AssertionError", "TEST_SUMMARY:")
            )
        ]
        summary_tail = " | ".join(exc_lines[-3:]) if exc_lines else " | ".join(lines[-2:])
        return (
            f"ran={self.ran}|err={sorted(self.error_tests)}|"
            f"fail={sorted(self.failed_tests)}|{summary_tail[:220]}"
        )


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


def _find_unused_starter_clues(
    code: str,
    starter_imports: dict[str, str],
    starter_constants: list[str],
    func_name: str = "",
) -> list[str]:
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
        body_loads = {
            sub.id
            for stmt in target_fn.body
            for sub in ast.walk(stmt)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
        }
        for p in params:
            if p not in body_loads:
                clues.append(f"Unused function parameter `{p}` in `{func_name}`.")

    for sym, stmt in starter_imports.items():
        if sym not in all_loads:
            clues.append(f"Unused starter import `{sym}` (from `{stmt}`).")
    for const in starter_constants:
        if const not in fn_loads:
            clues.append(f"Unused starter constant `{const}`.")
    return clues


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


def _defines_symbols(code: str, func_name: str, starter_constants: list[str]) -> list[str]:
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
    for const_name in starter_constants:
        if const_name not in top_defined:
            missing.append(f"Missing starter constant '{const_name}'.")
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


def _build_test_script(solution_code: str, test_code: str) -> tuple[str, int, int]:
    """Build combined verification script and return (script, test_start_line, epilogue_start_line)."""
    sol_futures, sol_body = _blank_main_and_extract_future(solution_code)
    test_futures, test_body = _blank_main_and_extract_future(test_code)
    all_futures = list(dict.fromkeys(sol_futures + test_futures))

    prefix_parts: list[str] = []
    if all_futures:
        prefix_parts.append("\n".join(all_futures))
    prefix_parts.append('import os as _h_os\n_h_os.environ.setdefault("MPLBACKEND", "Agg")\n')
    prefix_parts.append(sol_body)
    prefix = "\n".join(prefix_parts)

    test_marker = "\n# --- INDEPENDENT SPECIFICATION TESTS ---\n"
    test_start_line = prefix.count("\n") + 2
    before_epilogue = prefix + test_marker + test_body + "\n"
    epilogue_start_line = before_epilogue.count("\n") + 1
    full_script = before_epilogue + _TEST_RUNNER_EPILOGUE
    return full_script, test_start_line, epilogue_start_line


def _parse_name_list(text: str, prefix: str) -> set[str]:
    matches = re.findall(rf"^{prefix}:\s*(.*)$", text or "", flags=re.MULTILINE)
    if not matches:
        return set()
    raw = matches[-1].strip()
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def _attribute_failure(
    error_text: str,
    ran_ok: bool,
    failed: int,
    errors: int,
    test_start_line: int,
    epilogue_start_line: int,
    func_name: str,
) -> str:
    if not ran_ok:
        return "TEST_LOAD_ERROR: Test suite failed before executing tests (import, syntax, or setup crash)."

    # Inspect frames inside the generated script (excluding installed site-packages)
    frames = re.findall(r'File\s+"[^"]*?([^/\\"]+\.py)",\s+line\s+(\d+),\s+in\s+([^\s]+)', error_text or "")
    in_solution = False
    in_test_only = False
    for filename, lineno_s, fn in frames:
        if filename.startswith(("test_",)) or "site-packages" in filename:
            continue
        lineno = int(lineno_s)
        if lineno < test_start_line or fn == func_name:
            in_solution = True
        elif test_start_line <= lineno < epilogue_start_line:
            in_test_only = True

    if errors > 0 and in_solution:
        return "SOLUTION_RUNTIME_ERROR: Runtime exception raised inside the solution during test execution."
    if errors > 0 and in_test_only and not in_solution:
        return "TEST_RUNTIME_ERROR: Runtime exception occurred inside test code/setup without reaching solution failure."
    if failed > 0 and errors == 0:
        return "ASSERTION_MISMATCH: Solution executed without crashing, but failed one or more test assertions."
    return "MIXED_FAILURE: Tests reported both runtime errors and assertion mismatches."


def _parse_test_outcome(
    error_text: str,
    test_start_line: int,
    epilogue_start_line: int,
    func_name: str,
) -> _TestOutcome:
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

    out.attribution = _attribute_failure(
        error_text,
        out.ran_ok,
        out.failed,
        out.errors,
        test_start_line,
        epilogue_start_line,
        func_name,
    )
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


class IsolatedVerifySelectHarness(AgenticHarness):
    """Spec-faithful drafting with selective API introspection, test-load error isolation, and attributed rollback-safe repair."""

    MAX_CALLS = 4

    def _get_selective_api_docs(self, row: DataSetRow) -> tuple[str, str]:
        """Return (draft_api_docs, test_api_docs) selectively prioritized for third-party libraries."""
        libs = parse_libs_field(row.libs)
        if not libs:
            return "", ""
        third_party = [
            lib for lib in libs if lib.split(".")[0] not in _STDLIB_NAMES
        ]
        try:
            docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
        except Exception:
            return "", ""
        if not docs:
            return "", ""

        if third_party:
            # Give fuller API docs for drafting/repair and a compact excerpt for test generation
            # so blind tests use valid imports and signatures for installed third-party packages.
            return _truncate_text(docs, 2200), _truncate_text(docs, 1000)

        # Stdlib-only tasks need lighter reference for drafting and none for test generation.
        return _truncate_text(docs, 1200), ""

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
            "1. Keep the exact starter imports, constants, and function signature. Pay close attention to every "
            "starter import, constant, and parameter—they are strong clues to expected input types and behavior.\n"
            "2. Satisfy every explicit requirement literally: return types, tuple order, exact column/key/title/label "
            "names, filtering semantics, explicitly specified exceptions, and any doctest examples.\n"
            "3. Handle boundary cases and broad/underspecified input formats cleanly (e.g., empty or minimal inputs, "
            "varying string/date/path/container formats when not fixed by the spec).\n"
            "4. Stay strictly faithful to the specification: do NOT add unrequested transformations (such as extra "
            "rounding or stripping), do NOT add undocumented status/attribute checks or unnecessary extra kwargs on "
            "external or mocked objects, and do NOT hide or re-wrap standard exceptions with broad `except Exception` "
            "unless explicitly required.\n"
            "5. Use only APIs compatible with the installed library versions.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task:\n{instruction_prompt}\n"
        )

    def _test_prompt(self, instruction_prompt: str, func_name: str, test_api_docs: str) -> str:
        api_section = ""
        if test_api_docs:
            api_section = (
                "\nInstalled library API reference (use ONLY valid imports/signatures from this environment):\n"
                f"{test_api_docs}\n"
            )
        return (
            f"Write a concise `unittest.TestCase` test suite to independently verify `{func_name}` "
            "against ONLY the task specification and starter code below.\n"
            "Requirements:\n"
            "1. Write 3 to 5 focused `test_*` methods covering:\n"
            "   - Normal inputs (including any doctest example from the prompt verbatim if provided).\n"
            "   - Explicit return types, shapes/counts, exact required names/labels/values, and exact computation rules.\n"
            "   - Boundary cases (e.g., empty inputs, single items, alternative valid input formats implied by the wording) "
            "and explicitly specified exceptions.\n"
            f"2. Assume `{func_name}` is already defined in globals. Do NOT redefine or import `{func_name}`.\n"
            "3. Do NOT call `unittest.main()` or `sys.exit()`.\n"
            "4. Never make real network requests: mock external/network calls with `unittest.mock.patch` "
            "(keep mocks minimal and realistic, without asserting unrequested optional kwargs), use "
            "`tempfile.TemporaryDirectory()` for files, and keep inputs small and fast.\n"
            "5. Assert ONLY requirements explicitly stated or directly implied by the specification and starter code. "
            "Do NOT assert undocumented exact error message text, undocumented plot styling, or unseeded random values.\n"
            "Return ONLY one ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n"
        )

    def _test_repair_prompt(
        self,
        instruction_prompt: str,
        func_name: str,
        test_api_docs: str,
        broken_test_code: str,
        load_error: str,
    ) -> str:
        api_section = ""
        if test_api_docs:
            api_section = (
                "\nInstalled library API reference:\n"
                f"{test_api_docs}\n"
            )
        return (
            f"The independently generated `unittest.TestCase` suite for `{func_name}` crashed BEFORE any tests could "
            "execute (import, syntax, or module setup error).\n"
            "Fix the test suite so it imports cleanly and runs 3 to 5 focused specification tests.\n"
            f"Do NOT define or import `{func_name}` (assume it is already in globals), and do NOT call "
            "`unittest.main()` or `sys.exit()`.\n"
            "Return ONLY one ```python ... ``` code block containing the corrected test suite.\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Broken Test Suite:\n```python\n{_truncate_text(broken_test_code, 2400)}\n```\n\n"
            f"Load Error Output:\n```\n{_truncate_text(load_error, 1400)}\n```\n"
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
        starter_clues: list[str],
        prior_note: str = "",
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        clue_section = ""
        if starter_clues:
            clue_section = (
                "\nDiagnostic Notes (check whether any unused starter symbol or parameter reveals a misunderstood contract):\n"
                + "\n".join(f"- {c}" for c in starter_clues)
                + "\n"
            )

        ledger_lines = [f"- Failure Attribution: {outcome.attribution}"]
        if outcome.passed_tests:
            ledger_lines.append(
                f"- Passing Tests (preserve behavior): {', '.join(sorted(outcome.passed_tests))}"
            )
        if outcome.error_tests:
            ledger_lines.append(
                f"- Erroring Tests: {', '.join(sorted(outcome.error_tests))}"
            )
        if outcome.failed_tests:
            ledger_lines.append(
                f"- Failing Assertions: {', '.join(sorted(outcome.failed_tests))}"
            )
        if prior_note:
            ledger_lines.append(f"- Prior Attempt Feedback: {prior_note}")
        ledger_section = "\nVerification Summary:\n" + "\n".join(ledger_lines) + "\n"

        return (
            "An independently generated test suite failed when run against the current Python solution.\n"
            "Treat the test suite as potentially flawed, but do NOT dismiss genuine solution defects.\n"
            "Carefully re-read the task specification word-for-word and inspect the failure attribution and traceback:\n"
            "- If the solution has a genuine bug, crash, API mismatch, unhandled boundary/input format, missed "
            "specification requirement, unrequested transformation (such as extra rounding), broad silent `except`, "
            "or overly rigid check/extra kwarg on external/mocked objects, start your response with "
            "`VERDICT: FIX_SOLUTION` and provide the complete corrected solution while preserving passing tests.\n"
            "- If the solution is already strictly faithful to the specification and every remaining failure is "
            "caused solely by a demonstrable bug or undocumented assumption in the test suite, start your response "
            "with `VERDICT: TEST_BUG` and return the original solution unchanged.\n"
            "Never insert test-only mock checks (such as `MagicMock` or `Mock`) into the solution.\n"
            "Format your response as:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n"
            "Brief one-sentence reason.\n"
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
        missing = _defines_symbols(code, func_name, starter_constants)
        if missing:
            return False, "\n".join(missing)
        if _has_leaked_mock_artifacts(code, instruction_prompt):
            return False, "Solution references test/mock artifacts not present in the specification."
        script = _build_standalone_script(code)
        return run_python_sandbox(script, timeout_sec=10)

    def _run_tests(
        self,
        solution_code: str,
        test_code: str,
        func_name: str,
    ) -> tuple[bool, _TestOutcome]:
        script, test_start_line, epilogue_start_line = _build_test_script(
            solution_code, test_code
        )
        passed, err = run_python_sandbox(script, timeout_sec=15)
        if passed:
            return True, _TestOutcome(ran_ok=True, raw_output="")
        outcome = _parse_test_outcome(
            err, test_start_line, epilogue_start_line, func_name
        )
        return False, outcome

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="IsolatedVerifySelectHarness",
        )
        api_docs, test_api_docs = self._get_selective_api_docs(row)
        starter_imports, starter_constants = _extract_starter_symbols(row.instruction_prompt)
        func_name = _extract_target_func_name(row.instruction_prompt)
        calls_used = 0

        # Call 1: Spec-disciplined, selectively API-informed initial draft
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

        # Call 2 (or 3): Blind independent specification test generation (with selective 3rd-party API docs)
        test_code = ""
        if best_ok and calls_used < self.MAX_CALLS:
            raw_tests = client.generate(
                self._test_prompt(row.instruction_prompt, func_name, test_api_docs),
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

        # Execute tests with deterministic test-load isolation
        if best_ok and test_code:
            passed, initial_outcome = self._run_tests(best_sol, test_code, func_name)

            # Isolate broken test suites (ran=0 / import crash before tests run):
            # repair the TEST suite once instead of corrupting a clean solution.
            if not passed and not initial_outcome.ran_ok:
                trace.error_history.append(
                    f"[verify_test_load_error] {initial_outcome.raw_output[:600]}"
                )
                if calls_used < self.MAX_CALLS:
                    raw_fixed_tests = client.generate(
                        self._test_repair_prompt(
                            row.instruction_prompt,
                            func_name,
                            test_api_docs,
                            test_code,
                            initial_outcome.raw_output,
                        ),
                        usage=trace.usage,
                    )
                    calls_used += 1
                    if raw_fixed_tests:
                        extracted_fixed = _extract_code_safe(raw_fixed_tests)
                        fixed_valid, fixed_tests, fixed_reason = _sanitize_and_validate_tests(
                            extracted_fixed, func_name
                        )
                        if fixed_valid:
                            test_code = fixed_tests
                            passed, initial_outcome = self._run_tests(
                                best_sol, test_code, func_name
                            )
                            if not passed and not initial_outcome.ran_ok:
                                trace.error_history.append(
                                    f"[repaired_test_load_error] {initial_outcome.raw_output[:600]}"
                                )
                        else:
                            trace.error_history.append(
                                f"[call{calls_used}_invalid_repaired_tests] {fixed_reason}"
                            )

            # Only enter solution repair when tests actually loaded and ran (ran_ok=True)
            if not passed and initial_outcome.ran_ok:
                trace.error_history.append(
                    f"[verify_initial] {initial_outcome.raw_output[:600]}"
                )
                best_outcome = initial_outcome
                current_sol = best_sol
                current_outcome = initial_outcome
                prior_note = ""

                while calls_used < self.MAX_CALLS:
                    starter_clues = _find_unused_starter_clues(
                        current_sol, starter_imports, starter_constants, func_name
                    )
                    raw_repair = client.generate(
                        self._diagnostic_repair_prompt(
                            row.instruction_prompt,
                            api_docs,
                            current_sol,
                            test_code,
                            current_outcome,
                            starter_clues,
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
                            f"({cand_standalone_err[:200]}); rolled back to prior clean solution."
                        )
                        continue

                    cand_passed, cand_outcome = self._run_tests(
                        cand_sol, test_code, func_name
                    )
                    if cand_passed:
                        best_sol = cand_sol
                        break

                    trace.error_history.append(
                        f"[call{calls_used}_test_fail] {cand_outcome.raw_output[:600]}"
                    )

                    regressed_tests = best_outcome.passed_tests - cand_outcome.passed_tests
                    worsened_errors = (not cand_outcome.ran_ok) or (
                        cand_outcome.errors > best_outcome.errors
                    )
                    strictly_improved = (
                        cand_outcome.score > best_outcome.score
                        and cand_outcome.errors <= best_outcome.errors
                    )

                    if strictly_improved:
                        newly_fixed = sorted(cand_outcome.passed_tests - best_outcome.passed_tests)
                        best_sol = cand_sol
                        best_outcome = cand_outcome
                        current_sol = cand_sol
                        current_outcome = cand_outcome
                        prior_note = (
                            f"Previous repair improved results (newly passed: {', '.join(newly_fixed)})."
                            if newly_fixed
                            else "Previous repair reduced failures; resolve remaining issues without breaking passing tests."
                        )
                    elif regressed_tests or worsened_errors:
                        current_sol = best_sol
                        current_outcome = best_outcome
                        prior_note = (
                            f"Previous repair regressed passing tests ({', '.join(sorted(regressed_tests))}) "
                            "or introduced new runtime errors; rolled back to prior best solution."
                        )
                    elif cand_outcome.fingerprint == current_outcome.fingerprint:
                        current_sol = cand_sol
                        current_outcome = cand_outcome
                        prior_note = (
                            "Previous repair produced the exact same failure signature without progress. "
                            "Re-examine your core assumption about the specification, or choose VERDICT: TEST_BUG "
                            "if the failing test itself contains a demonstrable bug."
                        )
                    else:
                        current_sol = cand_sol
                        current_outcome = cand_outcome
                        prior_note = "Previous repair shifted the failure without improving total passing tests."

                    if verdict == "TEST_BUG":
                        break

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace