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
        """Higher tuple is better: ran cleanly, fewest runtime errors, fewest total bad, most passed."""
        if not self.ran_ok or self.ran <= 0:
            return (0, -999999, -999999, 0)
        return (1, -self.errors, -(self.failed + self.errors), self.passed)

    @property
    def failure_class(self) -> str:
        if not self.ran_ok:
            return "HARNESS_OR_SYNTAX_ERROR"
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


def _extract_spec_checklist(raw_text: str, max_chars: int = 900) -> str:
    """Extract the brief spec checklist written before the fenced test code block."""
    if not raw_text:
        return ""
    fence = re.search(r"```(?:python)?\s*\n", raw_text, flags=re.IGNORECASE)
    if not fence:
        return ""
    preamble = raw_text[:fence.start()].strip()
    if not preamble:
        return ""
    lines = [line.rstrip() for line in preamble.splitlines() if line.strip()]
    if not lines:
        return ""
    return _truncate_text("\n".join(lines), max_chars)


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


def _extract_starter_info(instruction_prompt: str, solution_code: str = "") -> tuple[str, list[str]]:
    text = instruction_prompt or ""
    anchor = re.search(r"starting with\s*:\s*", text, flags=re.IGNORECASE)
    region = text[anchor.end():] if anchor else text
    fences = list(re.finditer(r"```(?:python)?\s*\n", region, flags=re.IGNORECASE))

    constants: list[str] = []
    func_name = ""

    if fences:
        remainder = region[fences[-1].end():]
        close = re.search(r"\n`{2,3}\s*(?:\n|$)", remainder)
        block = (remainder[:close.start()] if close else remainder).strip("\n")
        if block:
            candidates = [block]
            if block.rstrip().endswith(":"):
                candidates.append(block.rstrip() + "\n    pass\n")
            for cand in candidates:
                try:
                    tree = ast.parse(cand)
                    for node in tree.body:
                        if isinstance(node, ast.Assign):
                            for target in node.targets:
                                if isinstance(target, ast.Name) and not target.id.startswith("__"):
                                    if target.id not in constants:
                                        constants.append(target.id)
                        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            func_name = node.name
                    break
                except SyntaxError:
                    continue

    if not func_name:
        matches = re.findall(
            r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(",
            text,
            flags=re.MULTILINE,
        )
        if matches:
            func_name = matches[-1]
        elif solution_code:
            try:
                ftree = ast.parse(solution_code)
                top_funcs = [
                    n.name
                    for n in ftree.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                if "task_func" in top_funcs:
                    func_name = "task_func"
                elif top_funcs:
                    func_name = top_funcs[-1]
            except SyntaxError:
                pass

    return func_name or "task_func", constants


def _check_solution_structure(
    code: str,
    func_name: str,
    starter_constants: list[str],
    instruction_prompt: str,
) -> list[str]:
    if not code or not code.strip():
        return ["Generated solution is empty."]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]

    errors: list[str] = []
    top_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    top_names.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top_names.add(node.target.id)

    if func_name and func_name not in top_names:
        errors.append(f"Missing expected top-level definition '{func_name}'.")

    for const_name in starter_constants:
        if const_name not in top_names:
            errors.append(f"Missing starter constant '{const_name}'.")

    prompt_text = instruction_prompt or ""
    leaked = sorted(
        {
            n.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Name)
            and n.id in _MOCK_ARTIFACT_NAMES
            and n.id not in prompt_text
        }
    )
    if leaked:
        errors.append(
            f"Solution contains test/mock artifact(s) not in specification: {', '.join(leaked)}."
        )

    return errors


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
    still_err = sorted(cand.error_tests & base.error_tests)
    still_fail = sorted(cand.failed_tests & base.failed_tests)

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
            f"Introduced new runtime error(s) (errors increased {base.errors} -> {cand.errors}; rolled back)."
        )
    if not newly_passed and not regressed and (still_err or still_fail):
        pers = still_err + still_fail
        notes.append(
            f"Did not resolve persistent failure(s) ({', '.join(pers)}). "
            "Reconsider your underlying assumption about the specification rather than repeating the same patch."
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


class SpecDecomposedVerifyHarness(AgenticHarness):
    """Spec-faithful drafting, checklist-decomposed blind testing with invalid-test recovery, and regression-free ledger repair."""

    MAX_CALLS = 4

    def _get_api_docs(self, row: DataSetRow) -> str:
        libs = parse_libs_field(row.libs)
        if not libs:
            return ""
        try:
            docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
            return _truncate_text(docs, 2300) if docs else ""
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
            "1. Keep the exact starter imports, constants, and function signature. Treat every starter import, "
            "constant, and parameter as a strong clue to expected input types and intended behavior.\n"
            "2. Satisfy every explicit requirement literally: return types, tuple order, exact column/key/title/label "
            "names, filtering rules, explicitly specified exceptions, and any doctest examples.\n"
            "3. Handle boundary cases and flexible input formats cleanly (e.g., empty inputs, varied date/string/"
            "URI/path/container formats when not fixed by the specification).\n"
            "4. Stay strictly faithful to the specification: do NOT add unrequested transformations (such as extra "
            "rounding or stripping), do NOT hardcode unrequested library parameters, do NOT add undocumented "
            "status/attribute checks or unnecessary extra kwargs on external or mocked objects, and do NOT hide "
            "errors with broad `except Exception` blocks unless specified.\n"
            "5. Use only APIs compatible with the installed library versions.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task:\n{instruction_prompt}\n"
        )

    def _test_prompt(self, instruction_prompt: str, func_name: str, api_docs: str) -> str:
        api_section = ""
        if api_docs:
            api_section = (
                "\nInstalled library API reference (use compatible library calls in tests):\n"
                f"{_truncate_text(api_docs, 1500)}\n"
            )
        return (
            f"Independently verify `{func_name}` using ONLY the task specification and starter code below.\n\n"
            "Step 1 — Specification Checklist (4 to 6 short bullets, <= 120 words, BEFORE the code block):\n"
            "- Signature & starter clues: every parameter, default, starter constant/import, and its expected role.\n"
            "- Return & computation contract: exact return types, tuple order, shapes, exact names/labels, and exact math/logic.\n"
            "- Conditional branches & input diversity: any conditional behavior stated in the spec and valid input formats "
            "not restricted to a single canonical format (e.g., varied date/string/URI/path/container/index formats or empty inputs).\n"
            "- Explicit exceptions & external boundaries: only exceptions/failure cases explicitly required by the spec.\n\n"
            "Step 2 — Independent `unittest.TestCase` Suite (ONE ```python ... ``` code block):\n"
            "1. Write 5 focused `test_*` methods aligned to the checklist, isolating distinct behaviors in separate methods:\n"
            "   - Normal inputs asserting concrete hand-verified output values, shapes/counts, return types, and exact required names/labels "
            "(include any doctest example verbatim if provided).\n"
            "   - Parameter & conditional-branch checks verifying every parameter and stated branch actually works as specified.\n"
            "   - Boundary & format-diversity checks (e.g., empty/minimal inputs, alternative valid input formats allowed by the spec).\n"
            "   - Explicitly specified exception checks (ONLY when exceptions are specified in the prompt).\n"
            f"2. Assume `{func_name}` is already defined in globals. Do NOT redefine or import `{func_name}`.\n"
            "3. Do NOT call `unittest.main()` or `sys.exit()`.\n"
            "4. Never make real network requests: patch external/network calls with `unittest.mock.patch` (ensure every "
            "decorated test method accepts the injected mock parameter(s)). Use minimal spec-aligned stubs/mocks—only "
            "expose attributes/methods required by the specification (include HTTP status/error methods only when error "
            "handling is part of the spec). Use `tempfile.TemporaryDirectory()` for files and keep tests fast.\n"
            "5. Assert ONLY requirements explicitly stated or directly implied by the specification and starter code. "
            "Do NOT assert undocumented exceptions, undocumented exact error message wording, undocumented plot styling, "
            "or unseeded random values.\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n"
        )

    def _test_repair_prompt(
        self,
        instruction_prompt: str,
        func_name: str,
        bad_tests: str,
        reason: str,
    ) -> str:
        return (
            f"The independent `unittest.TestCase` suite for `{func_name}` failed validation ({reason}).\n"
            "Fix the test suite so it is syntactically valid, references `{func_name}` from globals (without redefining "
            "or importing it), has at least 4 focused `test_*` methods with meaningful spec-grounded assertions, "
            "and does NOT call `unittest.main()` or `sys.exit()`.\n"
            "Return ONLY one complete ```python ... ``` code block.\n\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Broken Test Suite:\n```python\n{_truncate_text(bad_tests, 2400)}\n```\n"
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
            "The Python solution below failed structural checks or standalone import/execution.\n"
            "Fix the error while strictly satisfying the task specification and starter signature.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Error Output:\n```\n{_truncate_text(error_text, 1800)}\n```\n"
        )

    def _routed_repair_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        test_code: str,
        outcome: _TestOutcome,
        spec_checklist: str = "",
        prior_attempt_note: str = "",
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        checklist_section = ""
        if spec_checklist:
            checklist_section = (
                f"\nIndependent Specification Checklist:\n{spec_checklist}\n"
            )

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

        fclass = outcome.failure_class
        if fclass == "RUNTIME_ERROR":
            routing_guidance = (
                "Diagnostic Focus (RUNTIME_ERROR):\n"
                "- Trace the exact line raising the exception. Determine whether it is a genuine solution bug "
                "(e.g., API mismatch with installed library, unhandled valid input format/edge case, wrong type/shape "
                "assumption, or overly rigid unrequested attribute/status check on external/mocked objects) versus a "
                "broken mock or invalid setup inside the test itself.\n"
                "- If the bug is in the solution, fix the root cause cleanly without breaking passing tests.\n"
                "- Choose `VERDICT: TEST_BUG` ONLY if the solution satisfies every checklist item and the crash is "
                "purely a broken test setup.\n"
            )
        elif fclass == "ASSERTION_MISMATCH":
            routing_guidance = (
                "Diagnostic Focus (ASSERTION_MISMATCH):\n"
                "- The solution ran without crashing; verify the failing assertion step-by-step against the Task "
                "Specification and Independent Specification Checklist (recompute expected values/shapes by hand!).\n"
                "- Check for missed specification clauses, wrong axis/shape/computation, ignored parameters or starter "
                "imports, silent `except` blocks masking an API error, wrong return ordering/labels, or unrequested "
                "transformations.\n"
                "- Choose `VERDICT: TEST_BUG` ONLY after confirming line-by-line that the solution obeys every clause "
                "of the specification and the test clearly invents an undocumented requirement.\n"
            )
        else:
            routing_guidance = (
                "Diagnostic Focus (MIXED / GENERAL):\n"
                "- Fix runtime crashes first, then verify every failing assertion step-by-step against the Task "
                "Specification and Independent Specification Checklist.\n"
                "- Preserve all currently passing tests and avoid overfitting to any undocumented test assumption.\n"
            )

        return (
            "An independently generated test suite failed against the current Python solution.\n"
            "Treat the test suite as potentially flawed, but also guard against defending a flawed draft—verify "
            "each failure objectively against the Task Specification and Checklist.\n\n"
            f"Verification Ledger:\n{ledger_block}\n"
            f"{checklist_section}\n"
            f"{routing_guidance}"
            "Decision Rules:\n"
            "- If the solution has a genuine defect or missed specification requirement, start with "
            "`VERDICT: FIX_SOLUTION` and output the complete corrected solution.\n"
            "- If the solution is already strictly faithful to the specification and every remaining failure is "
            "caused solely by a bug or undocumented assumption in the test suite, start with `VERDICT: TEST_BUG` "
            "and return the original solution unchanged.\n"
            "- Never insert test-only mock checks (such as `MagicMock` or `Mock`) into the solution.\n"
            "Format your response as:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n"
            "Brief one-sentence root-cause reason.\n"
            "```python\n<complete self-contained solution>\n```\n"
            f"{api_section}\n"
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
        struct_errs = _check_solution_structure(
            code, func_name, starter_constants, instruction_prompt
        )
        if struct_errs:
            return False, "StructureError:\n- " + "\n- ".join(struct_errs)
        return run_python_sandbox(_build_standalone_script(code), timeout_sec=10)

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SpecDecomposedVerifyHarness",
        )
        api_docs = self._get_api_docs(row)
        func_name, starter_constants = _extract_starter_info(row.instruction_prompt)
        calls_used = 0

        # Call 1: Spec-faithful initial solution draft
        raw_draft = client.generate(
            self._draft_prompt(row.instruction_prompt, api_docs),
            usage=trace.usage,
        )
        calls_used += 1
        best_sol = _extract_code_safe(raw_draft)
        func_name, starter_constants = _extract_starter_info(row.instruction_prompt, best_sol)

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

        # Call 2 (or 3): Blind spec-decomposed checklist + independent tests (never shown the solution)
        test_code = ""
        spec_checklist = ""
        if best_ok and calls_used < self.MAX_CALLS:
            raw_tests = client.generate(
                self._test_prompt(row.instruction_prompt, func_name, api_docs),
                usage=trace.usage,
            )
            calls_used += 1
            spec_checklist = _extract_spec_checklist(raw_tests)
            extracted_tests = _extract_code_safe(raw_tests)
            tests_valid, cleaned_tests, test_reason = _sanitize_and_validate_tests(
                extracted_tests, func_name
            )
            if tests_valid:
                test_code = cleaned_tests
            else:
                trace.error_history.append(f"[call{calls_used}_invalid_tests] {test_reason}")
                # Recover once if test generation failed validation and budget still allows repair
                if calls_used < self.MAX_CALLS - 1:
                    raw_retry = client.generate(
                        self._test_repair_prompt(
                            row.instruction_prompt, func_name, extracted_tests or raw_tests, test_reason
                        ),
                        usage=trace.usage,
                    )
                    calls_used += 1
                    retry_tests = _extract_code_safe(raw_retry)
                    retry_valid, retry_cleaned, retry_reason = _sanitize_and_validate_tests(
                        retry_tests, func_name
                    )
                    if retry_valid:
                        test_code = retry_cleaned
                    else:
                        trace.error_history.append(
                            f"[call{calls_used}_invalid_tests] {retry_reason}"
                        )

        # Verify draft; stop immediately if all independent tests pass to preserve working solutions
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
                prior_note = ""

                while calls_used < self.MAX_CALLS:
                    raw_repair = client.generate(
                        self._routed_repair_prompt(
                            row.instruction_prompt,
                            api_docs,
                            current_sol,
                            test_code,
                            current_outcome,
                            spec_checklist=spec_checklist,
                            prior_attempt_note=prior_note,
                        ),
                        usage=trace.usage,
                    )
                    calls_used += 1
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
                            "Previous repair attempt failed structural/standalone check "
                            f"({cand_standalone_err[:220]}). Rolled back to clean baseline."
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
                        and not regressed_tests
                    )

                    if strictly_improved:
                        best_sol = cand_sol
                        best_outcome = cand_outcome
                        current_sol = cand_sol
                        current_outcome = cand_outcome
                        prior_note = delta_note
                    else:
                        if regressed_tests or cand_outcome.errors > best_outcome.errors or not cand_outcome.ran_ok:
                            current_sol = best_sol
                            current_outcome = best_outcome
                        else:
                            current_sol = cand_sol
                            current_outcome = cand_outcome
                        prior_note = delta_note

                    if verdict == "TEST_BUG":
                        break

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace