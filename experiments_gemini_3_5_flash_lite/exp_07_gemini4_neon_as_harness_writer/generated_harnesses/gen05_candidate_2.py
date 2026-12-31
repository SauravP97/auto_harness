import ast
import difflib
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
                        _parts.append(f"=== {_t} ===\n{_tb[-1000:]}")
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
                        _failed_msgs.append(f"=== {_n} ===\n{_r_tb.format_exc()[-1000:]}")
                    except Exception:
                        _errors += 1
                        _failed_msgs.append(f"=== {_n} ===\n{_r_tb.format_exc()[-1000:]}")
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
        body_loads: set[str] = set()
        for stmt in target_fn.body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    body_loads.add(sub.id)
        for p in params:
            if p not in body_loads:
                clues.append(f"Unused parameter `{p}` in `{func_name}`.")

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


def _parse_test_score(error_text: str) -> tuple[int, int, int, int]:
    """Higher tuple is better: (ran_ok, -(failed+errors), -errors, passed)."""
    matches = re.findall(
        r"TEST_SUMMARY:\s*ran=(\d+)\s+failed=(\d+)\s+errors=(\d+)",
        error_text or "",
    )
    if matches:
        ran, failed, errors = (int(x) for x in matches[-1])
        if ran > 0:
            bad = failed + errors
            passed = max(0, ran - bad)
            return (1, -bad, -errors, passed)
    return (0, -999999, -999999, 0)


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


def _parse_selection(raw_text: str) -> str:
    lines = [line.strip() for line in (raw_text or "").splitlines() if line.strip()]
    for line in lines[:12]:
        cleaned = line.replace("*", "").replace("#", "").replace("`", "").strip()
        match = re.search(
            r"SELECT\s*:\s*(?:CANDIDATE\s+)?([AB])\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).upper()
    return "B"


def _compute_diff(code_a: str, code_b: str, max_chars: int = 2200) -> str:
    diff_lines = list(
        difflib.unified_diff(
            (code_a or "").splitlines(),
            (code_b or "").splitlines(),
            fromfile="Candidate_A",
            tofile="Candidate_B",
            lineterm="",
            n=2,
        )
    )
    if not diff_lines:
        return "(No textual differences)"
    return _truncate_text("\n".join(diff_lines), max_chars)


def _error_signature(error_text: str) -> str:
    lines = [ln.strip() for ln in (error_text or "").splitlines() if ln.strip()]
    key_lines = [
        ln
        for ln in lines
        if any(tok in ln for tok in ("Error:", "Exception:", "FAILED", "TEST_SUMMARY:", "==="))
    ]
    picked = key_lines[-3:] if key_lines else lines[-3:]
    return " | ".join(picked)[:300]


class DifferentialSelectVerifyHarness(AgenticHarness):
    """Spec-faithful draft + blind tests, with forced-fix repair and pairwise differential candidate selection."""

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
            "1. Keep the exact starter imports, constants, and function signature. Pay close attention to every "
            "starter import, constant, and parameter—they are strong clues to expected input types and behavior.\n"
            "2. Satisfy every explicit requirement literally: return types, tuple order, exact column/key/title/label "
            "names, filtering semantics, explicitly specified exceptions, and any doctest examples.\n"
            "3. Handle boundary cases and broad/underspecified input formats cleanly (e.g., empty or minimal inputs, "
            "varying string/date/container formats when not fixed by the spec).\n"
            "4. Stay strictly faithful to the specification: do NOT add unrequested transformations (such as extra "
            "rounding or stripping), do NOT add undocumented status/attribute checks or extra kwargs on external or "
            "mocked objects, and do NOT catch/re-wrap or silently suppress standard exceptions unless explicitly required.\n"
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
            "1. Write 3 to 5 focused `test_*` methods covering:\n"
            "   - Normal inputs (including any doctest example from the prompt verbatim if provided).\n"
            "   - Explicit return types, shapes/counts, exact required names/labels/values, and exact filtering rules.\n"
            "   - Boundary cases (e.g., empty inputs, single items, alternative input formats implied by the wording) "
            "and explicitly specified exceptions.\n"
            f"2. Assume `{func_name}` is already defined in globals. Do NOT redefine or import `{func_name}`.\n"
            "3. Do NOT call `unittest.main()` or `sys.exit()`.\n"
            "4. Never make real network requests: mock external/network calls with `unittest.mock.patch` "
            "(keep mocks minimal and realistic), use `tempfile.TemporaryDirectory()` for files, and keep inputs small and fast.\n"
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

    def _repair_candidate_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        test_code: str,
        error_text: str,
        starter_clues: list[str],
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        clue_section = ""
        if starter_clues:
            clue_section = (
                "\nStarter Symbol Notes (check whether any unused symbol reveals a misunderstood contract):\n"
                + "\n".join(f"- {c}" for c in starter_clues)
                + "\n"
            )
        return (
            "An independently generated test suite failed against Candidate A below.\n"
            "Your job is to produce an improved, spec-faithful Candidate B that resolves the root cause of the failure.\n"
            "Carefully inspect the traceback and re-read the specification word-for-word for:\n"
            "- Genuine bugs, crashes, API mismatches, unhandled boundary or input formats, or missed requirements.\n"
            "- Unrequested transformations (such as extra rounding or stripping), unrequested library kwargs "
            "(such as hardcoded timeouts/headers), overly rigid attribute checks (such as status_code checks) on "
            "external/mocked objects, or broad `except Exception` blocks hiding real errors.\n"
            "Keep Candidate B strictly faithful to the specification: never insert test-only hacks or `MagicMock`/`Mock` checks.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}"
            f"{clue_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Candidate A (failed tests):\n```python\n{solution_code}\n```\n\n"
            f"Independent Test Suite:\n```python\n{_truncate_text(test_code, 2600)}\n```\n\n"
            f"Test Failure Output:\n```\n{_truncate_text(error_text, 2000)}\n```\n"
        )

    def _pairwise_judge_prompt(
        self,
        instruction_prompt: str,
        cand_a: str,
        cand_b: str,
        diff_text: str,
        initial_err: str,
        clues_a: list[str],
        clues_b: list[str],
    ) -> str:
        clues_note = ""
        if clues_a or clues_b:
            parts = []
            if clues_a:
                parts.append("Candidate A unused symbols: " + "; ".join(clues_a))
            if clues_b:
                parts.append("Candidate B unused symbols: " + "; ".join(clues_b))
            clues_note = "\nStatic Notes:\n" + "\n".join(f"- {p}" for p in parts) + "\n"
        return (
            "You are judging two runnable Python solutions for the task below:\n"
            "- Candidate A FAILED an independently generated specification test suite.\n"
            "- Candidate B PASSED all tests in that same test suite.\n"
            "Because the test suite was auto-generated, it may occasionally contain an undocumented assumption. "
            "Inspect the exact behavioral diff (`Candidate_A -> Candidate_B`) strictly against the Task Specification:\n"
            "- Choose `SELECT: B` if Candidate B fixes a genuine bug, crash, unhandled boundary/input format, "
            "missed requirement, unrequested transformation (e.g., extra rounding), unrequested kwarg, overly rigid "
            "attribute/status check, or silent broad `except` — while remaining faithful to the specification.\n"
            "- Choose `SELECT: A` ONLY if Candidate A already strictly obeys the specification AND Candidate B "
            "introduced a clear specification violation or test-only hack purely to satisfy a buggy test.\n"
            "Respond with ONLY:\n"
            "SELECT: B  (or SELECT: A)\n"
            "One-sentence justification grounded in the specification.\n"
            f"{clues_note}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Failure that separated A from B:\n```\n{_truncate_text(initial_err, 1200)}\n```\n\n"
            f"Unified Diff (Candidate_A -> Candidate_B):\n```diff\n{diff_text}\n```\n\n"
            f"Candidate A:\n```python\n{_truncate_text(cand_a, 2400)}\n```\n\n"
            f"Candidate B:\n```python\n{_truncate_text(cand_b, 2400)}\n```\n"
        )

    def _second_repair_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        current_sol: str,
        test_code: str,
        current_err: str,
        prior_note: str,
        starter_clues: list[str],
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        clue_section = ""
        if starter_clues:
            clue_section = (
                "\nStarter Symbol Notes:\n"
                + "\n".join(f"- {c}" for c in starter_clues)
                + "\n"
            )
        return (
            "A first repair attempt still failed the independently generated test suite.\n"
            f"Prior Repair Diagnostic: {prior_note}\n"
            "Step back and re-read the Task Specification word-for-word, questioning earlier assumptions about "
            "input formats, data types, library APIs, and edge cases:\n"
            "- If the solution still has a real bug, missed edge case, or wrong assumption, start with "
            "`VERDICT: FIX_SOLUTION` and provide a genuinely revised complete solution (do NOT repeat the failed patch).\n"
            "- If the current solution strictly satisfies the specification and the failure is caused solely by a "
            "demonstrable bug or undocumented assumption in the test suite, start with `VERDICT: TEST_BUG` and return "
            "the cleanest spec-faithful solution.\n"
            "Never insert test-only mock checks (`MagicMock`/`Mock`).\n"
            "Format your response as:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n"
            "Brief one-sentence reason.\n"
            "```python\n<complete self-contained solution>\n```\n"
            f"{api_section}"
            f"{clue_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{current_sol}\n```\n\n"
            f"Independent Test Suite:\n```python\n{_truncate_text(test_code, 2500)}\n```\n\n"
            f"Latest Error Output:\n```\n{_truncate_text(current_err, 2000)}\n```\n"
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
            harness_name="DifferentialSelectVerifyHarness",
        )
        api_docs = self._get_api_docs(row)
        starter_imports, starter_constants = _extract_starter_symbols(row.instruction_prompt)
        func_name = _extract_target_func_name(row.instruction_prompt)
        calls_used = 0

        # Call 1: Spec-disciplined, API-informed initial draft (Candidate A)
        raw_draft = client.generate(
            self._draft_prompt(row.instruction_prompt, api_docs),
            usage=trace.usage,
        )
        calls_used += 1
        draft_a = extract_python_code(raw_draft)
        func_name = _extract_target_func_name(row.instruction_prompt, draft_a)

        a_ok, standalone_err = self._check_standalone(
            draft_a, func_name, row.instruction_prompt
        )
        if not a_ok:
            trace.error_history.append(f"[call1_standalone] {standalone_err[:500]}")
            if calls_used < self.MAX_CALLS:
                raw_fix = client.generate(
                    self._standalone_repair_prompt(
                        row.instruction_prompt, api_docs, draft_a, standalone_err
                    ),
                    usage=trace.usage,
                )
                calls_used += 1
                cand = extract_python_code(raw_fix)
                cand_ok, cand_err = self._check_standalone(
                    cand, func_name, row.instruction_prompt
                )
                if cand_ok:
                    draft_a = cand
                    a_ok = True
                else:
                    trace.error_history.append(f"[call2_standalone] {cand_err[:500]}")
                    if _is_valid_python(cand) and not _is_valid_python(draft_a):
                        draft_a = cand

        best_sol = draft_a

        # Call 2 (or 3): Independent specification test generation (blind to Candidate A)
        test_code = ""
        if a_ok and calls_used < self.MAX_CALLS:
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

        # Verify Candidate A; if it passes, preserve it without unnecessary rewrites
        if a_ok and test_code:
            a_passed, initial_err = run_python_sandbox(
                _build_test_script(draft_a, test_code),
                timeout_sec=15,
            )

            if not a_passed and calls_used < self.MAX_CALLS:
                trace.error_history.append(f"[verify_initial] {initial_err[:600]}")
                best_score = _parse_test_score(initial_err)
                clues_a = _find_unused_starter_clues(
                    draft_a, starter_imports, starter_constants, func_name
                )

                # Call 3: Forced spec-faithful repair (Candidate B, no premature TEST_BUG bailout)
                raw_b = client.generate(
                    self._repair_candidate_prompt(
                        row.instruction_prompt,
                        api_docs,
                        draft_a,
                        test_code,
                        initial_err,
                        clues_a,
                    ),
                    usage=trace.usage,
                )
                calls_used += 1
                cand_b = extract_python_code(raw_b)

                b_ok, b_standalone_err = self._check_standalone(
                    cand_b, func_name, row.instruction_prompt
                )
                b_passed = False
                b_err = b_standalone_err
                b_unchanged = cand_b.strip() == draft_a.strip()

                if not b_ok:
                    trace.error_history.append(
                        f"[call{calls_used}_standalone] {b_standalone_err[:500]}"
                    )
                elif b_unchanged:
                    b_err = initial_err
                else:
                    b_passed, b_err = run_python_sandbox(
                        _build_test_script(cand_b, test_code),
                        timeout_sec=15,
                    )
                    if not b_passed:
                        trace.error_history.append(
                            f"[call{calls_used}_test_fail] {b_err[:600]}"
                        )
                        b_score = _parse_test_score(b_err)
                        if b_score > best_score:
                            best_sol = cand_b
                            best_score = b_score

                if b_passed:
                    # Candidate B passed all independent tests!
                    # Use Call 4 as a lightweight pairwise differential spec judge (A vs B)
                    # to protect against overfitting to a genuinely buggy test.
                    if calls_used < self.MAX_CALLS and not b_unchanged:
                        clues_b = _find_unused_starter_clues(
                            cand_b, starter_imports, starter_constants, func_name
                        )
                        diff_text = _compute_diff(draft_a, cand_b)
                        raw_judge = client.generate(
                            self._pairwise_judge_prompt(
                                row.instruction_prompt,
                                draft_a,
                                cand_b,
                                diff_text,
                                initial_err,
                                clues_a,
                                clues_b,
                            ),
                            usage=trace.usage,
                            max_output_tokens=512,
                        )
                        calls_used += 1
                        selected = _parse_selection(raw_judge)
                        best_sol = draft_a if selected == "A" else cand_b
                    else:
                        best_sol = cand_b

                elif calls_used < self.MAX_CALLS:
                    # Candidate B did not pass; use Call 4 for an alternative root-cause repair or adjudication
                    sig_a = _error_signature(initial_err)
                    sig_b = _error_signature(b_err)
                    if not b_ok:
                        prior_note = f"Previous repair failed standalone check ({sig_b})."
                        current_sol = draft_a
                        current_err = initial_err
                    elif b_unchanged:
                        prior_note = "Previous repair made no changes to Candidate A."
                        current_sol = draft_a
                        current_err = initial_err
                    elif sig_a and sig_b == sig_a:
                        prior_note = (
                            f"Previous repair produced the exact same failure ({sig_b}). "
                            "Reconsider the underlying assumption rather than making a minor tweak."
                        )
                        current_sol = cand_b
                        current_err = b_err
                    else:
                        prior_note = f"Previous repair changed the failure to: {sig_b}."
                        current_sol = cand_b
                        current_err = b_err

                    clues_cur = _find_unused_starter_clues(
                        current_sol, starter_imports, starter_constants, func_name
                    )
                    raw_c = client.generate(
                        self._second_repair_prompt(
                            row.instruction_prompt,
                            api_docs,
                            current_sol,
                            test_code,
                            current_err,
                            prior_note,
                            clues_cur,
                        ),
                        usage=trace.usage,
                    )
                    calls_used += 1
                    verdict_c = _parse_verdict(raw_c)
                    cand_c = extract_python_code(raw_c)

                    if verdict_c != "TEST_BUG" or (
                        _is_valid_python(cand_c) and cand_c.strip() != best_sol.strip()
                    ):
                        c_ok, c_standalone_err = self._check_standalone(
                            cand_c, func_name, row.instruction_prompt
                        )
                        if not c_ok:
                            trace.error_history.append(
                                f"[call{calls_used}_standalone] {c_standalone_err[:500]}"
                            )
                        else:
                            c_passed, c_err = run_python_sandbox(
                                _build_test_script(cand_c, test_code),
                                timeout_sec=15,
                            )
                            if c_passed:
                                best_sol = cand_c
                            else:
                                trace.error_history.append(
                                    f"[call{calls_used}_test_fail] {c_err[:600]}"
                                )
                                c_score = _parse_test_score(c_err)
                                if c_score > best_score:
                                    best_sol = cand_c
                                    best_score = c_score

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace