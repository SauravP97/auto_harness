import ast
from dataclasses import dataclass
import re
import sys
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
                        _parts.append(f"=== {_t} ===\n{_tb[-1100:]}")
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
                _failed = 0
                _errors = 0
                for _n, _f in _fns:
                    try:
                        _f()
                    except AssertionError:
                        _failed += 1
                        _failed_msgs.append(f"=== {_n} ===\n{_r_tb.format_exc()[-1100:]}")
                    except Exception:
                        _errors += 1
                        _failed_msgs.append(f"=== {_n} ===\n{_r_tb.format_exc()[-1100:]}")
                if _failed_msgs:
                    _r_sys.stderr.write("\n".join(_failed_msgs[:6]) + "\n")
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


@dataclass
class _TestEval:
    standalone_ok: bool
    ran_ok: bool = False
    passed_all: bool = False
    ran: int = 0
    failed: int = 0
    errors: int = 0
    error_text: str = ""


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


def _extract_expected_func_name(instruction_prompt: str, fallback_code: str = "") -> str:
    matches = re.findall(
        r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(",
        instruction_prompt,
        flags=re.MULTILINE,
    )
    if matches:
        return matches[-1]
    if fallback_code:
        try:
            tree = ast.parse(fallback_code)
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


def _parse_test_summary(error_text: str) -> tuple[bool, int, int, int]:
    matches = re.findall(
        r"TEST_SUMMARY:\s*ran=(\d+)\s+failed=(\d+)\s+errors=(\d+)",
        error_text or "",
    )
    if matches:
        ran, failed, errors = (int(x) for x in matches[-1])
        if ran > 0:
            return True, ran, failed, errors
    return False, 0, 0, 0


def _eval_rank(ev: _TestEval) -> tuple[int, int, int, int, int]:
    if not ev.standalone_ok:
        return (0, 0, 0, 0, 0)
    if ev.passed_all:
        return (3, 1, 0, 0, ev.ran)
    if ev.ran_ok:
        bad = ev.failed + ev.errors
        return (2, 1, -bad, -ev.errors, max(0, ev.ran - bad))
    return (1, 0, 0, 0, 0)


def _parse_adjudication_verdict(raw_text: str) -> str:
    lines = [line.strip() for line in (raw_text or "").splitlines() if line.strip()]
    for line in lines[:12]:
        cleaned = line.replace("*", "").replace("#", "").strip()
        match = re.search(
            r"VERDICT\s*:\s*(KEEP_A|KEEP_B|SYNTHESIZE)\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).upper()
    return "SYNTHESIZE"


class DualDraftSelectionHarness(AgenticHarness):
    """Diverse dual-draft generation with independent test-backed candidate selection and differential synthesis."""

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

    def _candidate_a_prompt(self, instruction_prompt: str) -> str:
        # Clean baseline prompt preserving strong one-shot behavior.
        return (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{instruction_prompt}\n"
        )

    def _candidate_b_prompt(self, instruction_prompt: str, api_docs: str) -> str:
        api_section = ""
        if api_docs:
            api_section = (
                "\nInstalled library API reference (use signatures compatible with this environment):\n"
                f"{api_docs}\n"
            )
        return (
            "Solve the programming task below using a careful specification-first approach.\n"
            "First, write a brief structured analysis (5-8 bullet points, NO code blocks in the analysis) covering:\n"
            "- Starter code clues: exact imports, constants, and parameter signature, and what each imported symbol "
            "and parameter name implies about expected input types and behavior.\n"
            "- Literal contract: exact return types/shapes, exact column/key/title/label names, filtering rules, "
            "doctest examples, and explicitly required exceptions.\n"
            "- Edge cases & alternative formats: empty inputs, single-item inputs, varying string/date/collection "
            "formats, numerical vs categorical data, or URL vs local file paths when mentioned.\n"
            "- Simplicity & mock safety: avoid unrequested extra output (such as extra blank rows or columns), "
            "arbitrary unrequested overrides, or undocumented attribute/status checks on external/mocked objects.\n"
            "Then provide ONLY ONE complete, self-contained ```python ... ``` code block implementing the solution.\n"
            f"{api_section}\n"
            f"Task:\n{instruction_prompt}\n"
        )

    def _test_prompt(self, instruction_prompt: str, func_name: str) -> str:
        return (
            f"Write a concise `unittest.TestCase` test suite to independently verify `{func_name}` "
            "strictly against the specification below.\n"
            "Requirements:\n"
            "1. Write 4 to 6 focused `test_*` methods covering:\n"
            "   - Normal inputs (including any doctest example from the prompt verbatim if provided).\n"
            "   - Explicit return types, shapes/row counts, exact required names/labels/keys/filtering rules.\n"
            "   - Edge cases (empty inputs, single items, alternative input types/formats implied by the spec "
            "such as categorical vs numeric, list vs scalar, non-ISO formats, or local files when mentioned).\n"
            "   - Explicitly specified exceptions.\n"
            f"2. Assume `{func_name}` is already defined in globals. Do NOT redefine or import `{func_name}`.\n"
            "3. Do NOT call `unittest.main()` or `sys.exit()`.\n"
            "4. Never make real network calls: mock HTTP/URL/external calls with `unittest.mock.patch` (keep mocks "
            "realistic and simple), use `tempfile.TemporaryDirectory()` for files, and keep test data small and fast.\n"
            "5. Assert ONLY requirements explicitly stated or directly implied by the specification and starter code. "
            "Do NOT assert undocumented exact error message text, unseeded random values, or undocumented styling.\n"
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
            "The Python solution below failed syntax, symbol, or import verification.\n"
            "Fix the error while strictly satisfying the task specification.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Error Output:\n```\n{_truncate_text(error_text, 1800)}\n```\n"
        )

    def _adjudicate_dual_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        cand_a: str,
        eval_a: _TestEval,
        cand_b: str,
        eval_b: _TestEval,
        test_code: str,
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        return (
            "Two independent candidate solutions (Candidate A and Candidate B) both failed at least one test "
            "in an independently generated specification test suite.\n"
            "Treat the test suite as potentially flawed. Carefully compare Candidate A, Candidate B, their tracebacks, "
            "and the task specification word-for-word:\n"
            "- If Candidate A is already faithful to the specification and its failure is solely due to a bug or "
            "undocumented assumption in the test suite, respond with `VERDICT: KEEP_A`.\n"
            "- If Candidate B is already faithful to the specification and its failure is solely due to a bug or "
            "undocumented assumption in the test suite, respond with `VERDICT: KEEP_B`.\n"
            "- Otherwise, respond with `VERDICT: SYNTHESIZE` and write ONE complete, self-contained corrected "
            "Python solution combining the valid parts of A and B and fixing all real specification bugs, edge cases, "
            "or API mismatches.\n"
            "Format:\n"
            "VERDICT: KEEP_A  (or KEEP_B or SYNTHESIZE)\n"
            "Brief one-sentence justification.\n"
            "```python\n<complete solution if SYNTHESIZE>\n```\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Independent Test Suite:\n```python\n{_truncate_text(test_code, 2200)}\n```\n\n"
            f"Candidate A:\n```python\n{_truncate_text(cand_a, 2400)}\n```\n"
            f"Candidate A Error Output (failed={eval_a.failed}, errors={eval_a.errors}):\n"
            f"```\n{_truncate_text(eval_a.error_text, 1400)}\n```\n\n"
            f"Candidate B:\n```python\n{_truncate_text(cand_b, 2400)}\n```\n"
            f"Candidate B Error Output (failed={eval_b.failed}, errors={eval_b.errors}):\n"
            f"```\n{_truncate_text(eval_b.error_text, 1400)}\n```\n"
        )

    def _adjudicate_single_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        cand: str,
        ev: _TestEval,
        test_code: str,
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        return (
            "The candidate Python solution below failed an independently generated test suite.\n"
            "Treat the test suite as potentially flawed. Re-read the task specification word-for-word:\n"
            "- If the solution is already faithful to the specification and the failure is solely caused by a test bug "
            "or undocumented assumption, respond with `VERDICT: KEEP_A`.\n"
            "- Otherwise, respond with `VERDICT: SYNTHESIZE` and provide the complete corrected solution.\n"
            "Format:\n"
            "VERDICT: KEEP_A  (or SYNTHESIZE)\n"
            "Brief one-sentence justification.\n"
            "```python\n<complete solution if SYNTHESIZE>\n```\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Independent Test Suite:\n```python\n{_truncate_text(test_code, 2400)}\n```\n\n"
            f"Candidate Solution:\n```python\n{_truncate_text(cand, 2800)}\n```\n"
            f"Execution Error Output (failed={ev.failed}, errors={ev.errors}):\n"
            f"```\n{_truncate_text(ev.error_text, 1800)}\n```\n"
        )

    def _check_standalone(self, code: str, expected_func: str) -> tuple[bool, str]:
        if not _is_valid_python(code):
            return False, "SyntaxError: generated code is empty or not valid Python."
        if expected_func and not _defines_symbol(code, expected_func):
            return False, f"Missing expected top-level definition '{expected_func}'."
        script = _build_standalone_script(code)
        return run_python_sandbox(script, timeout_sec=10)

    def _evaluate_candidate(self, code: str, test_code: str, expected_func: str) -> _TestEval:
        ok, standalone_err = self._check_standalone(code, expected_func)
        if not ok:
            return _TestEval(standalone_ok=False, error_text=standalone_err)
        passed, err = run_python_sandbox(_build_test_script(code, test_code), timeout_sec=12)
        if passed:
            return _TestEval(standalone_ok=True, ran_ok=True, passed_all=True, ran=1)
        ran_ok, ran, failed, errors = _parse_test_summary(err)
        return _TestEval(
            standalone_ok=True,
            ran_ok=ran_ok,
            passed_all=False,
            ran=ran,
            failed=failed,
            errors=errors,
            error_text=err,
        )

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="DualDraftSelectionHarness",
        )
        expected_func = _extract_expected_func_name(row.instruction_prompt)
        api_docs = self._get_selective_api_docs(row)
        calls_used = 0

        # Call 1: Baseline Candidate A (preserves strong one-shot distribution)
        raw_a = client.generate(self._candidate_a_prompt(row.instruction_prompt), usage=trace.usage)
        calls_used += 1
        cand_a = extract_python_code(raw_a)
        expected_func = _extract_expected_func_name(row.instruction_prompt, cand_a)
        a_ok, a_err = self._check_standalone(cand_a, expected_func)
        if not a_ok:
            trace.error_history.append(f"[candA_standalone] {a_err[:400]}")

        # Call 2: Spec-decomposed, API-informed independent Candidate B
        cand_b = ""
        b_ok = False
        b_err = ""
        if calls_used < self.MAX_CALLS:
            raw_b = client.generate(
                self._candidate_b_prompt(row.instruction_prompt, api_docs),
                usage=trace.usage,
            )
            calls_used += 1
            cand_b = extract_python_code(raw_b)
            b_ok, b_err = self._check_standalone(cand_b, expected_func)
            if not b_ok:
                trace.error_history.append(f"[candB_standalone] {b_err[:400]}")

        # Case 0: Neither candidate passes standalone check -> repair standalone directly
        if not a_ok and not b_ok:
            best_sol = cand_b if (_is_valid_python(cand_b) and not _is_valid_python(cand_a)) else cand_a
            best_err = b_err if best_sol == cand_b else a_err
            while calls_used < self.MAX_CALLS:
                raw_fix = client.generate(
                    self._standalone_repair_prompt(
                        row.instruction_prompt, api_docs, best_sol, best_err
                    ),
                    usage=trace.usage,
                )
                calls_used += 1
                cand_fix = extract_python_code(raw_fix)
                fix_ok, fix_err = self._check_standalone(cand_fix, expected_func)
                if fix_ok:
                    best_sol = cand_fix
                    break
                trace.error_history.append(f"[call{calls_used}_standalone] {fix_err[:400]}")
                if _is_valid_python(cand_fix) and not _is_valid_python(best_sol):
                    best_sol = cand_fix
                    best_err = fix_err
            trace.final_solution = best_sol
            trace.turns_used = calls_used
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        # Call 3: Independent specification test suite generation
        test_code = ""
        if calls_used < self.MAX_CALLS:
            raw_tests = client.generate(
                self._test_prompt(row.instruction_prompt, expected_func),
                usage=trace.usage,
            )
            calls_used += 1
            extracted_tests = extract_python_code(raw_tests)
            tests_valid, cleaned_tests, test_reason = _sanitize_and_validate_tests(
                extracted_tests, expected_func
            )
            if tests_valid:
                test_code = cleaned_tests
            else:
                trace.error_history.append(f"[call{calls_used}_invalid_tests] {test_reason}")
                # Retry test generation once if both candidates are standalone-valid and need ranking
                if a_ok and b_ok and calls_used < self.MAX_CALLS:
                    raw_tests2 = client.generate(
                        self._test_prompt(row.instruction_prompt, expected_func),
                        usage=trace.usage,
                    )
                    calls_used += 1
                    extracted_tests2 = extract_python_code(raw_tests2)
                    tests_valid2, cleaned_tests2, test_reason2 = _sanitize_and_validate_tests(
                        extracted_tests2, expected_func
                    )
                    if tests_valid2:
                        test_code = cleaned_tests2
                    else:
                        trace.error_history.append(f"[call{calls_used}_invalid_tests] {test_reason2}")

        if not test_code:
            best_sol = cand_a if a_ok else cand_b
            trace.final_solution = best_sol
            trace.turns_used = calls_used
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        # Evaluate standalone-valid candidate(s) against the shared independent test suite
        eval_a = (
            self._evaluate_candidate(cand_a, test_code, expected_func)
            if a_ok
            else _TestEval(standalone_ok=False, error_text=a_err)
        )
        eval_b = (
            self._evaluate_candidate(cand_b, test_code, expected_func)
            if b_ok
            else _TestEval(standalone_ok=False, error_text=b_err)
        )

        if a_ok and not eval_a.passed_all:
            trace.error_history.append(f"[candA_tests] {eval_a.error_text[:500]}")
        if b_ok and not eval_b.passed_all:
            trace.error_history.append(f"[candB_tests] {eval_b.error_text[:500]}")

        # Selection rule when at least one candidate passes all tests:
        # - If both pass, preserve Candidate A (baseline) to avoid unnecessary regressions.
        # - If exactly one passes, pick it immediately (2-of-3 independent consensus).
        if eval_a.passed_all:
            best_sol = cand_a
        elif eval_b.passed_all:
            best_sol = cand_b
        else:
            # Neither passed all tests: select stronger current candidate as fallback
            if _eval_rank(eval_b) > _eval_rank(eval_a):
                best_sol = cand_b
                best_eval = eval_b
            else:
                best_sol = cand_a if a_ok else cand_b
                best_eval = eval_a if a_ok else eval_b

            # Call 4: Differential adjudication & synthesis
            if calls_used < self.MAX_CALLS:
                if a_ok and b_ok:
                    adj_prompt = self._adjudicate_dual_prompt(
                        row.instruction_prompt,
                        api_docs,
                        cand_a,
                        eval_a,
                        cand_b,
                        eval_b,
                        test_code,
                    )
                else:
                    adj_prompt = self._adjudicate_single_prompt(
                        row.instruction_prompt,
                        api_docs,
                        best_sol,
                        best_eval,
                        test_code,
                    )

                raw_adj = client.generate(adj_prompt, usage=trace.usage)
                calls_used += 1
                verdict = _parse_adjudication_verdict(raw_adj)

                if verdict == "KEEP_A" and a_ok:
                    if eval_a.errors == 0 or _eval_rank(eval_a) >= _eval_rank(eval_b):
                        best_sol = cand_a
                elif verdict == "KEEP_B" and b_ok:
                    if eval_b.errors == 0 or _eval_rank(eval_b) >= _eval_rank(eval_a):
                        best_sol = cand_b
                else:
                    cand_c = extract_python_code(raw_adj)
                    if cand_c and cand_c.strip():
                        eval_c = self._evaluate_candidate(cand_c, test_code, expected_func)
                        if not eval_c.passed_all:
                            trace.error_history.append(
                                f"[candC_tests] {eval_c.error_text[:500]}"
                            )
                        if eval_c.passed_all or _eval_rank(eval_c) > _eval_rank(best_eval):
                            best_sol = cand_c

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace