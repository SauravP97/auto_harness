import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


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
                    _r_sys.stderr.write("TEST_SUMMARY: ran=0 failed=0 errors=1\nNo unittest methods executed.\n")
                    _r_sys.exit(1)
                if not _res.wasSuccessful():
                    _parts = []
                    for _t, _tb in (_res.failures + _res.errors)[:6]:
                        _parts.append(f"=== {_t} ===\n{_tb[-1200:]}")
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
                    _r_sys.stderr.write("TEST_SUMMARY: ran=0 failed=0 errors=1\nNo test functions found.\n")
                    _r_sys.exit(1)
                _failed_msgs = []
                for _n, _f in _fns:
                    try:
                        _f()
                    except Exception:
                        _failed_msgs.append(f"=== {_n} ===\n{_r_tb.format_exc()[-1200:]}")
                if _failed_msgs:
                    _r_sys.stderr.write("\n".join(_failed_msgs[:6]) + "\n")
                    _r_sys.stderr.write(f"TEST_SUMMARY: ran={len(_fns)} failed={len(_failed_msgs)} errors=0\n")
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
    if len(text) <= max_chars:
        return text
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


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    left, right = test.left, test.comparators[0]

    def _is_name_dunder(n: ast.AST) -> bool:
        return isinstance(n, ast.Name) and n.id == "__name__"

    def _is_main_str(n: ast.AST) -> bool:
        return isinstance(n, ast.Constant) and n.value == "__main__"

    return (_is_name_dunder(left) and _is_main_str(right)) or (
        _is_main_str(left) and _is_name_dunder(right)
    )


def _extract_target_func_name(instruction_prompt: str, solution_code: str = "") -> str:
    matches = re.findall(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", instruction_prompt, flags=re.MULTILINE)
    if matches:
        return matches[-1]
    if solution_code:
        try:
            tree = ast.parse(solution_code)
            top_funcs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
            if "task_func" in top_funcs:
                return "task_func"
            if top_funcs:
                return top_funcs[-1]
        except SyntaxError:
            pass
    return "task_func"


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
            if isinstance(fn, ast.Attribute) and fn.attr == "main":
                continue
            if isinstance(fn, ast.Name) and fn.id == "main":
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
    for line in (raw_text or "").splitlines()[:12]:
        upper = line.strip().upper()
        if "VERDICT:" in upper:
            if "TEST_BUG" in upper:
                return "TEST_BUG"
            if "FIX_SOLUTION" in upper:
                return "FIX_SOLUTION"
    return "FIX_SOLUTION"


class SpecVerifyRepairHarness(AgenticHarness):
    """Spec-grounded drafting, independent specification testing, and regression-aware repair."""

    MAX_CALLS = 4

    def _get_api_docs(self, row: DataSetRow) -> str:
        libs = parse_libs_field(row.libs)
        if not libs:
            return ""
        try:
            docs = introspect_libs(row.libs, row.instruction_prompt) or ""
            docs = docs.strip()
            return _truncate_text(docs, 2400) if docs else ""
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
            "1. Keep the exact starter imports, constants, and function signature. Pay close attention to every "
            "imported symbol in the starter code as a cue to intended behavior.\n"
            "2. Satisfy every explicit requirement in the prompt: return types, exact column/key/title/label names, "
            "filtering rules, specified exceptions, and any doctest examples.\n"
            "3. Handle edge cases cleanly (e.g., empty inputs, invalid inputs when validation is specified, "
            "mixed or varying-length inputs).\n"
            "4. Use only APIs compatible with the installed library versions.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task:\n{instruction_prompt}\n"
        )

    def _test_prompt(self, instruction_prompt: str, func_name: str) -> str:
        return (
            f"Write a concise `unittest.TestCase` test suite to independently verify `{func_name}` "
            "against ONLY the problem specification below.\n"
            "Requirements for the test suite:\n"
            "1. Write 3 to 5 focused `test_*` methods covering:\n"
            "   - Basic normal inputs (include any doctest example from the prompt if given).\n"
            "   - Explicit return types, shapes/lengths, exact required names/labels/values.\n"
            "   - Specified edge cases (e.g., empty inputs) and explicitly specified exceptions.\n"
            f"2. Assume `{func_name}` is already defined in the global namespace. Do NOT redefine or import `{func_name}`.\n"
            "3. Do NOT call `unittest.main()`.\n"
            "4. Do NOT make real network requests; mock network/external calls with `unittest.mock.patch` "
            "and use `tempfile.TemporaryDirectory()` for any filesystem tests.\n"
            "5. Test ONLY requirements explicitly stated or directly implied by the specification and starter code. "
            "Do NOT assert undocumented exact error message strings, undocumented plot styles/titles, "
            "or unseeded random outputs.\n"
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
            "The Python solution below failed to import or compile in the execution environment.\n"
            "Fix the error while strictly satisfying the task specification.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}\n"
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
        error_text: str,
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        return (
            "An independently generated test suite failed when run against the current Python solution.\n"
            "Treat the test suite as potentially flawed. Carefully re-read the task specification word-for-word "
            "and inspect the traceback to determine the root cause:\n"
            "- If the solution has a genuine bug, crash, API mismatch, unhandled edge case, or missed specification "
            "requirement, start your response with `VERDICT: FIX_SOLUTION` and provide the complete corrected solution.\n"
            "- If the solution is already faithful to the specification and the failure is caused solely by a bug or "
            "undocumented assumption in the test suite, start your response with `VERDICT: TEST_BUG` and return the "
            "original solution unchanged.\n"
            "Format your response as:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n"
            "Brief one-sentence reason.\n"
            "```python\n<complete self-contained solution>\n```\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Independent Test Suite:\n```python\n{_truncate_text(test_code, 3000)}\n```\n\n"
            f"Execution Error Output:\n```\n{_truncate_text(error_text, 2200)}\n```\n"
        )

    def _check_standalone(self, code: str) -> tuple[bool, str]:
        if not _is_valid_python(code):
            return False, "SyntaxError: generated code is empty or not valid Python."
        script = _build_standalone_script(code)
        return run_python_sandbox(script, timeout_sec=10)

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SpecVerifyRepairHarness",
        )
        api_docs = self._get_api_docs(row)
        func_name = _extract_target_func_name(row.instruction_prompt)
        calls_used = 0

        # Call 1: Spec-grounded initial solution draft
        raw_draft = client.generate(
            self._draft_prompt(row.instruction_prompt, api_docs),
            usage=trace.usage,
        )
        calls_used += 1
        best_sol = extract_python_code(raw_draft)
        func_name = _extract_target_func_name(row.instruction_prompt, best_sol)

        best_standalone_ok, standalone_err = self._check_standalone(best_sol)
        if not best_standalone_ok:
            trace.error_history.append(f"[call1_standalone] {standalone_err[:500]}")
            # Call 2: Repair immediate syntax/import crash before generating tests
            if calls_used < self.MAX_CALLS:
                raw_fix = client.generate(
                    self._standalone_repair_prompt(
                        row.instruction_prompt, api_docs, best_sol, standalone_err
                    ),
                    usage=trace.usage,
                )
                calls_used += 1
                cand = extract_python_code(raw_fix)
                cand_ok, cand_err = self._check_standalone(cand)
                if cand_ok:
                    best_sol = cand
                    best_standalone_ok = True
                else:
                    trace.error_history.append(f"[call2_standalone] {cand_err[:500]}")
                    if _is_valid_python(cand) and not _is_valid_python(best_sol):
                        best_sol = cand

        # Generate independent specification tests (without showing the solution)
        test_code = ""
        if best_standalone_ok and calls_used < self.MAX_CALLS:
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

        # Verify solution against independent tests and perform regression-aware repair if needed
        if best_standalone_ok and test_code:
            test_script = _build_test_script(best_sol, test_code)
            passed, err = run_python_sandbox(test_script, timeout_sec=15)

            if not passed:
                trace.error_history.append(f"[verify_initial] {err[:600]}")
                best_fail_count = _parse_failure_count(err)
                current_sol = best_sol
                current_err = err

                while calls_used < self.MAX_CALLS:
                    raw_repair = client.generate(
                        self._diagnostic_repair_prompt(
                            row.instruction_prompt,
                            api_docs,
                            current_sol,
                            test_code,
                            current_err,
                        ),
                        usage=trace.usage,
                    )
                    calls_used += 1
                    verdict = _parse_verdict(raw_repair)
                    cand_sol = extract_python_code(raw_repair)

                    if verdict == "TEST_BUG":
                        if not _is_valid_python(cand_sol) or cand_sol.strip() == best_sol.strip():
                            break

                    cand_standalone_ok, cand_standalone_err = self._check_standalone(cand_sol)
                    if not cand_standalone_ok:
                        trace.error_history.append(
                            f"[call{calls_used}_standalone] {cand_standalone_err[:500]}"
                        )
                        current_sol = cand_sol if _is_valid_python(cand_sol) else best_sol
                        current_err = cand_standalone_err
                        continue

                    cand_passed, cand_err = run_python_sandbox(
                        _build_test_script(cand_sol, test_code),
                        timeout_sec=15,
                    )
                    if cand_passed:
                        best_sol = cand_sol
                        break

                    trace.error_history.append(f"[call{calls_used}_test_fail] {cand_err[:600]}")
                    cand_fail_count = _parse_failure_count(cand_err)

                    if _is_strictly_better(cand_fail_count, best_fail_count):
                        best_sol = cand_sol
                        best_fail_count = cand_fail_count

                    if verdict == "TEST_BUG":
                        break

                    current_sol = cand_sol
                    current_err = cand_err

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace