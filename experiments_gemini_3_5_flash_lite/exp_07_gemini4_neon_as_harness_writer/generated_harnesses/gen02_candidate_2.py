import ast
import re
import sys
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
                _res = _r_ut.TextTestRunner(stream=_r_sys.stderr, verbosity=1).run(_suite)
                _ran = _res.testsRun
                _failed = len(_res.failures)
                _errors = len(_res.errors)
                if _ran == 0:
                    _r_sys.stderr.write("No unittest methods executed.\nTEST_SUMMARY: ran=0 failed=0 errors=1\n")
                    _r_sys.exit(1)
                if not _res.wasSuccessful():
                    _parts = []
                    for _t, _tb in (_res.failures + _res.errors)[:5]:
                        _parts.append(f"=== {_t} ===\n{_tb[-650:]}")
                    _r_sys.stderr.write("\n".join(_parts) + "\n")
                    _r_sys.stderr.write(f"TEST_SUMMARY: ran={_ran} failed={_failed} errors={_errors}\n")
                    _r_sys.exit(1)
            else:
                _fns = [
                    (_n, _f)
                    for _n, _f in list(globals().items())
                    if _n.startswith("test_") and callable(_f)
                ]
                if not _fns:
                    _r_sys.stderr.write("No test functions found.\nTEST_SUMMARY: ran=0 failed=0 errors=1\n")
                    _r_sys.exit(1)
                _failed_msgs = []
                _failed = 0
                _errors = 0
                for _n, _f in _fns:
                    try:
                        _f()
                    except AssertionError:
                        _failed += 1
                        _failed_msgs.append(f"=== {_n} ===\n{_r_tb.format_exc()[-650:]}")
                    except Exception:
                        _errors += 1
                        _failed_msgs.append(f"=== {_n} ===\n{_r_tb.format_exc()[-650:]}")
                if _failed_msgs:
                    _r_sys.stderr.write("\n".join(_failed_msgs[:5]) + "\n")
                    _r_sys.stderr.write(f"TEST_SUMMARY: ran={len(_fns)} failed={_failed} errors={_errors}\n")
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
            funcs = [
                n.name
                for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if "task_func" in funcs:
                return "task_func"
            if funcs:
                return funcs[-1]
        except SyntaxError:
            pass
    return "task_func"


def _defines_symbol(code: str, symbol: str) -> bool:
    if not symbol:
        return True
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == symbol:
                return True
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == symbol:
                    return True
    return False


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


def _parse_failure_count(error_text: str) -> tuple[bool, int, int]:
    matches = re.findall(
        r"TEST_SUMMARY:\s*ran=(\d+)\s+failed=(\d+)\s+errors=(\d+)",
        error_text or "",
    )
    if matches:
        ran, failed, errors = (int(x) for x in matches[-1])
        if ran > 0:
            bad = failed + errors
            return True, bad, max(0, ran - bad)
    return False, 999999, 0


def _is_strictly_better(
    cand_fc: tuple[bool, int, int],
    best_fc: tuple[bool, int, int] | None,
) -> bool:
    if best_fc is None:
        return cand_fc[0]
    if cand_fc[0] and not best_fc[0]:
        return True
    if cand_fc[0] and best_fc[0]:
        if cand_fc[1] < best_fc[1]:
            return True
        if cand_fc[1] == best_fc[1] and cand_fc[2] > best_fc[2]:
            return True
    return False


def _parse_verdict(raw_text: str) -> str:
    lines = [line.strip() for line in (raw_text or "").splitlines() if line.strip()]
    for line in lines[:15]:
        cleaned = line.replace("*", "").replace("#", "").strip()
        match = re.search(
            r"VERDICT\s*:\s*(TEST_BUG|FIX_SOLUTION)\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).upper()
    return "FIX_SOLUTION"


class SpecDecomposeVerifyHarness(AgenticHarness):
    """Upfront specification decomposition prior to drafting, followed by independent verification and regression-guarded repair."""

    MAX_CALLS = 4

    def _get_selective_api_docs(self, row: DataSetRow) -> str:
        libs = parse_libs_field(row.libs)
        if not libs:
            return ""
        stdlib = getattr(sys, "stdlib_module_names", set())
        has_third_party = any(lib.split(".")[0] not in stdlib for lib in libs)
        if not has_third_party:
            return ""
        try:
            docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
            return _truncate_text(docs, 2000) if docs else ""
        except Exception:
            return ""

    def _decompose_prompt(self, instruction_prompt: str, api_docs: str) -> str:
        api_section = (
            f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        )
        return (
            "Before writing any code, produce a concise, structured specification contract for the programming task below.\n"
            "Do NOT write Python code. Keep each section to 2-4 crisp bullet points.\n\n"
            "Include these 5 sections:\n"
            "1. INTERFACE & STARTER CLUES: Exact function signature, defaults, starter constants, and what each starter "
            "import signals about the expected mechanism or data types.\n"
            "2. LITERAL OUTPUT & SEMANTIC CONTRACT: Exact return types/tuple order, exact required names/keys/columns/"
            "labels/titles, exact filtering or aggregation semantics (read every quantifier carefully), and any doctest "
            "inputs/outputs verbatim.\n"
            "3. INPUT & FORMAT FLEXIBILITY: Identify every parameter whose format, container shape, schema, or source "
            "representation is left broad or underspecified by the wording, and specify how to accept all reasonable "
            "representations implied by the specification cleanly.\n"
            "4. SCOPE DISCIPLINE (EXPLICIT EXCEPTIONS & DO-NOT-ADD): List ONLY exceptions/validations explicitly required "
            "by the specification. Note any unrequested checks, unrequested attribute/method calls on external objects, "
            "or unrequested exception wrapping that should NOT be added.\n"
            "5. BOUNDARY CASES & API NOTES: Empty/single-element/missing/mixed-type edge cases and any version-specific "
            "parameter names or behavior from the installed API reference.\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n"
        )

    def _implement_prompt(
        self,
        instruction_prompt: str,
        spec_plan: str,
        api_docs: str,
    ) -> str:
        api_section = (
            f"\nInstalled library API reference (use signatures compatible with this environment):\n{api_docs}\n"
            if api_docs
            else ""
        )
        plan_section = (
            f"\nDecomposed Specification Contract (use as a checklist; if anything conflicts with the task specification, "
            f"follow the task specification literally):\n{_truncate_text(spec_plan, 2600)}\n"
            if spec_plan
            else ""
        )
        return (
            "Write a complete, self-contained Python solution (with all required imports) for the task below.\n"
            "Preserve the exact starter imports, constants, and function signature.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}"
            f"{plan_section}\n"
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
            f"Verification Error:\n```\n{_truncate_text(error_text, 1800)}\n```\n"
        )

    def _test_prompt(self, instruction_prompt: str, func_name: str) -> str:
        return (
            f"Write a concise `unittest.TestCase` test suite to independently verify `{func_name}` "
            "against ONLY the task specification below.\n"
            "Requirements:\n"
            "1. Write 3 to 5 focused `test_*` methods covering:\n"
            "   - Normal inputs (including any doctest example from the prompt verbatim if given).\n"
            "   - Explicit return types, shapes/counts, exact required names/labels/values, and exact filtering rules.\n"
            "   - Boundary/edge cases (e.g., empty inputs, alternative input formats implied by the wording) and "
            "explicitly specified exceptions.\n"
            f"2. Assume `{func_name}` is already defined in globals. Do NOT redefine or import `{func_name}`.\n"
            "3. Do NOT call `unittest.main()` or `sys.exit()`.\n"
            "4. Do NOT make real network requests; mock external calls with `unittest.mock.patch` (keep mocks minimal "
            "and realistic) and use `tempfile.TemporaryDirectory()` for any filesystem tests.\n"
            "5. Assert ONLY requirements explicitly stated or directly implied by the specification and starter code. "
            "Do NOT assert undocumented exact error messages, undocumented styling, or unseeded random values.\n"
            "Return ONLY one ```python ... ``` code block.\n\n"
            f"Task Specification:\n{instruction_prompt}\n"
        )

    def _diagnostic_repair_prompt(
        self,
        instruction_prompt: str,
        spec_plan: str,
        api_docs: str,
        solution_code: str,
        test_code: str,
        error_text: str,
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        plan_section = (
            f"\nSpecification Contract Notes:\n{_truncate_text(spec_plan, 1600)}\n"
            if spec_plan
            else ""
        )
        return (
            "An independently generated test suite failed when run against the current Python solution.\n"
            "Treat the test suite as potentially flawed. Carefully re-read the task specification word-for-word "
            "and inspect the traceback to determine the root cause:\n"
            "- If the solution has a genuine bug, crash, API mismatch, unhandled edge case, missed specification "
            "requirement, or unrequested rigid check on external objects, start your response with "
            "`VERDICT: FIX_SOLUTION` and provide the complete corrected solution.\n"
            "- If the solution is already faithful to the specification and the failure is caused solely by a bug or "
            "undocumented assumption in the test suite, start your response with `VERDICT: TEST_BUG` and return the "
            "original solution unchanged.\n"
            "Never insert test-only mock checks (such as `MagicMock` or `Mock`) into the solution.\n"
            "Format your response as:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n"
            "Brief one-sentence reason.\n"
            "```python\n<complete self-contained solution>\n```\n"
            f"{api_section}"
            f"{plan_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Independent Test Suite:\n```python\n{_truncate_text(test_code, 2600)}\n```\n\n"
            f"Execution Error Output:\n```\n{_truncate_text(error_text, 2000)}\n```\n"
        )

    def _check_standalone(
        self,
        code: str,
        func_name: str,
        instruction_prompt: str,
    ) -> tuple[bool, str]:
        if not _is_valid_python(code):
            return False, "SyntaxError: generated code is empty or not valid Python."
        if func_name and not _defines_symbol(code, func_name):
            return False, f"Missing expected top-level definition '{func_name}'."
        if _has_leaked_mock_artifacts(code, instruction_prompt):
            return False, "Solution references test/mock artifacts not present in the specification."
        script = _build_standalone_script(code)
        return run_python_sandbox(script, timeout_sec=10)

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SpecDecomposeVerifyHarness",
        )
        api_docs = self._get_selective_api_docs(row)
        func_name = _extract_target_func_name(row.instruction_prompt)
        calls_used = 0

        # Call 1: Upfront specification decomposition (before drafting any code)
        spec_plan = (
            client.generate(
                self._decompose_prompt(row.instruction_prompt, api_docs),
                usage=trace.usage,
                max_output_tokens=1200,
            )
            or ""
        ).strip()
        calls_used += 1

        # Call 2: Specification-grounded implementation
        raw_draft = client.generate(
            self._implement_prompt(row.instruction_prompt, spec_plan, api_docs),
            usage=trace.usage,
        )
        calls_used += 1
        best_sol = extract_python_code(raw_draft)
        func_name = _extract_target_func_name(row.instruction_prompt, best_sol)

        best_ok, standalone_err = self._check_standalone(
            best_sol, func_name, row.instruction_prompt
        )
        if not best_ok:
            trace.error_history.append(f"[call2_standalone] {standalone_err[:500]}")
            while not best_ok and calls_used < self.MAX_CALLS:
                raw_fix = client.generate(
                    self._standalone_repair_prompt(
                        row.instruction_prompt, api_docs, best_sol, standalone_err
                    ),
                    usage=trace.usage,
                )
                calls_used += 1
                cand = extract_python_code(raw_fix)
                cand_ok, cand_err = self._check_standalone(
                    cand, func_name, row.instruction_prompt
                )
                if cand_ok:
                    best_sol = cand
                    best_ok = True
                    break
                trace.error_history.append(f"[call{calls_used}_standalone] {cand_err[:500]}")
                if _is_valid_python(cand) and not _is_valid_python(best_sol):
                    best_sol = cand
                    standalone_err = cand_err
                else:
                    standalone_err = cand_err

        # Call 3: Independent specification test generation (only when budget allows both testing and repair)
        test_code = ""
        if best_ok and calls_used <= self.MAX_CALLS - 2:
            raw_tests = client.generate(
                self._test_prompt(row.instruction_prompt, func_name),
                usage=trace.usage,
            )
            calls_used += 1
            extracted_tests = extract_python_code(raw_tests)
            tests_valid, cleaned_tests, test_reason = _sanitize_and_validate_tests(
                extracted_tests, func_name
            )
            if tests_valid:
                test_code = cleaned_tests
            else:
                trace.error_history.append(f"[call{calls_used}_invalid_tests] {test_reason}")

        # Verify solution against independent tests; perform regression-guarded repair only on failure
        if best_ok and test_code:
            passed, err = run_python_sandbox(
                _build_test_script(best_sol, test_code),
                timeout_sec=15,
            )
            if not passed:
                trace.error_history.append(f"[verify_initial] {err[:600]}")
                best_fail_count = _parse_failure_count(err)

                if calls_used < self.MAX_CALLS:
                    raw_repair = client.generate(
                        self._diagnostic_repair_prompt(
                            row.instruction_prompt,
                            spec_plan,
                            api_docs,
                            best_sol,
                            test_code,
                            err,
                        ),
                        usage=trace.usage,
                    )
                    calls_used += 1
                    verdict = _parse_verdict(raw_repair)
                    cand_sol = extract_python_code(raw_repair)

                    if verdict != "TEST_BUG" and cand_sol and cand_sol.strip() != best_sol.strip():
                        cand_ok, cand_standalone_err = self._check_standalone(
                            cand_sol, func_name, row.instruction_prompt
                        )
                        if not cand_ok:
                            trace.error_history.append(
                                f"[call{calls_used}_standalone] {cand_standalone_err[:500]}"
                            )
                        else:
                            cand_passed, cand_err = run_python_sandbox(
                                _build_test_script(cand_sol, test_code),
                                timeout_sec=15,
                            )
                            if cand_passed:
                                best_sol = cand_sol
                            else:
                                trace.error_history.append(
                                    f"[call{calls_used}_test_fail] {cand_err[:600]}"
                                )
                                cand_fail_count = _parse_failure_count(cand_err)
                                if _is_strictly_better(cand_fail_count, best_fail_count):
                                    best_sol = cand_sol

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace