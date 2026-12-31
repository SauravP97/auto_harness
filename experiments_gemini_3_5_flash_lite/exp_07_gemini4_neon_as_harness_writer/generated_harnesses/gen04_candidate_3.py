import ast
from dataclasses import dataclass, field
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
                    _r_sys.stderr.write("No unittest methods executed.\nTEST_SUMMARY: ran=0 failed=0 errors=1\n")
                    _r_sys.exit(1)
                if not _res.wasSuccessful():
                    _parts = []
                    for _t, _tb in (_res.failures + _res.errors)[:5]:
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
                        _failed_msgs.append(f"=== {_n} ===\n{_r_tb.format_exc()[-1100:]}")
                    except Exception:
                        _errors += 1
                        _failed_msgs.append(f"=== {_n} ===\n{_r_tb.format_exc()[-1100:]}")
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

_MOCK_ARTIFACT_NAMES = {"MagicMock", "Mock", "AsyncMock", "NonCallableMock"}


@dataclass
class _StarterSpec:
    func_name: str = "task_func"
    pos_args: list[str] = field(default_factory=list)
    kwonly_args: list[str] = field(default_factory=list)
    has_vararg: bool = False
    starter_imports: dict[str, str] = field(default_factory=dict)
    starter_constants: list[str] = field(default_factory=list)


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
    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", raw_text or "", flags=re.DOTALL | re.IGNORECASE)
    for block in reversed(fenced):
        candidate = block.strip()
        if _is_valid_python(candidate):
            return candidate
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
    fences = list(re.finditer(r"```(?:python)?\s*\n", region, flags=re.IGNORECASE))
    if not fences:
        return ""
    remainder = region[fences[-1].end():]
    close = re.search(r"\n`{2,3}\s*(?:\n|$)", remainder)
    return (remainder[:close.start()] if close else remainder).strip("\n")


def _extract_starter_spec(instruction_prompt: str, fallback_code: str = "") -> _StarterSpec:
    spec = _StarterSpec()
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
                    spec.starter_imports[bound] = stmt
            elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    mod = node.module or ""
                    stmt = f"from {mod} import {alias.name}" + (
                        f" as {alias.asname}" if alias.asname else ""
                    )
                    spec.starter_imports[bound] = stmt
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and not target.id.startswith("__"):
                        if target.id not in spec.starter_constants:
                            spec.starter_constants.append(target.id)
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and not node.target.id.startswith("__"):
                    if node.target.id not in spec.starter_constants:
                        spec.starter_constants.append(node.target.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                top_funcs.append(node)

        if top_funcs:
            fn = top_funcs[-1]
            spec.func_name = fn.name
            spec.pos_args = [a.arg for a in (fn.args.posonlyargs + fn.args.args)]
            spec.kwonly_args = [a.arg for a in fn.args.kwonlyargs]
            spec.has_vararg = fn.args.vararg is not None
            return spec

    matches = re.findall(
        r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(",
        instruction_prompt or "",
        flags=re.MULTILINE,
    )
    if matches:
        spec.func_name = matches[-1]
    elif fallback_code:
        try:
            ftree = ast.parse(fallback_code)
            top_funcs = [
                n.name for n in ftree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if "task_func" in top_funcs:
                spec.func_name = "task_func"
            elif top_funcs:
                spec.func_name = top_funcs[-1]
        except SyntaxError:
            pass
    return spec


def _check_solution_integrity(
    code: str,
    spec: _StarterSpec,
    instruction_prompt: str,
) -> tuple[list[str], list[str]]:
    """Return (hard_errors, diagnostic_clues) without rejecting valid solutions on soft clues."""
    hard_errors: list[str] = []
    clues: list[str] = []

    if not code or not code.strip():
        return ["Generated code is empty."], []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"], []

    target_fn = None
    top_defined: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_defined.add(node.name)
            if node.name == spec.func_name:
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
        hard_errors.append(f"Missing expected top-level function '{spec.func_name}'.")
    else:
        if spec.pos_args or spec.kwonly_args:
            sol_pos = [a.arg for a in (target_fn.args.posonlyargs + target_fn.args.args)]
            sol_kwonly = [a.arg for a in target_fn.args.kwonlyargs]
            sol_required_pos = len(sol_pos) - len(target_fn.args.defaults)
            if not spec.has_vararg and sol_required_pos > len(spec.pos_args):
                hard_errors.append(
                    f"Function '{spec.func_name}' requires {sol_required_pos} positional args, "
                    f"but starter signature has {len(spec.pos_args)} ({spec.pos_args})."
                )
            if target_fn.args.kwarg is None:
                actual_named = set(sol_pos + sol_kwonly)
                missing = [p for p in (spec.pos_args + spec.kwonly_args) if p not in actual_named]
                if missing:
                    hard_errors.append(
                        f"Function '{spec.func_name}' is missing starter parameter(s): {', '.join(missing)}."
                    )

        # Collect diagnostic clues about unused parameters (used only during repair)
        body_loads = {
            sub.id
            for stmt in target_fn.body
            for sub in ast.walk(stmt)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
        }
        uses_locals = any(
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and sub.func.id in ("locals", "vars")
            for stmt in target_fn.body
            for sub in ast.walk(stmt)
        )
        if not uses_locals:
            params = [
                a.arg
                for a in (target_fn.args.posonlyargs + target_fn.args.args + target_fn.args.kwonlyargs)
                if a.arg not in ("self", "cls") and not a.arg.startswith("_")
            ]
            unused_params = [p for p in params if p not in body_loads]
            if unused_params:
                clues.append(
                    f"Starter parameter(s) unused in '{spec.func_name}': {', '.join(unused_params)}."
                )

    for const_name in spec.starter_constants:
        if const_name not in top_defined:
            hard_errors.append(f"Missing starter constant '{const_name}'.")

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
        hard_errors.append(
            f"Solution references test/mock artifact(s) not in specification: {', '.join(leaked_mocks)}."
        )

    # Diagnostic clues about unused starter imports/constants (never force rewrites alone)
    all_loads = {
        sub.id
        for node in tree.body
        if not isinstance(node, (ast.Import, ast.ImportFrom))
        for sub in ast.walk(node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    }
    for sym, stmt in spec.starter_imports.items():
        if sym not in all_loads:
            clues.append(f"Unused starter import `{sym}` (from `{stmt}`).")

    return hard_errors, clues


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
    for line in (raw_text or "").splitlines()[:12]:
        cleaned = line.replace("*", "").replace("#", "").strip()
        match = re.search(
            r"VERDICT\s*:\s*(TEST_BUG|FIX_SOLUTION)\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).upper()
    return "FIX_SOLUTION"


class InlineContractVerifyHarness(AgenticHarness):
    """Inline specification-contract decomposition before drafting, blind boundary verification, and regression-safe repair."""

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

    def _contract_draft_prompt(self, instruction_prompt: str, api_docs: str) -> str:
        api_section = ""
        if api_docs:
            api_section = (
                "\nInstalled library API reference (use signatures compatible with this environment):\n"
                f"{api_docs}\n"
            )
        return (
            "Solve the Python programming task below in two compact parts within this single response.\n\n"
            "PART 1 — SPEC_CONTRACT (plain text only, NO code fences, 6 concise bullet lines, <= 120 words total):\n"
            "- SIGNATURE_AND_STARTER: Exact starter signature, constants, and the concrete role of each starter import and parameter.\n"
            "- INPUT_FORMATS: Valid input types/formats and boundary cases (when a format such as dates, paths/URIs, or containers is not pinned down by the spec, plan flexible handling).\n"
            "- CORE_LOGIC: Exact required computation, filtering, ordering, and doctest behavior.\n"
            "- OUTPUT_CONTRACT: Exact return type(s), tuple order, and exact column/index/key/title/label/error strings.\n"
            "- EXCEPTIONS: Only the exceptions explicitly required by the spec (never hide bugs with broad `except Exception` blocks unless specified).\n"
            "- FAITHFULNESS_GUARD: Unrequested assumptions to AVOID (no unrequested rounding/stripping, no hardcoded overrides of library defaults unless specified, no undocumented status/attribute checks on external or mocked objects, no unnecessary extra arguments to standard calls).\n\n"
            "PART 2 — SOLUTION:\n"
            "Immediately follow the SPEC_CONTRACT with ONLY ONE complete, self-contained ```python ... ``` code block "
            "implementing the contract faithfully with APIs compatible with the installed library versions.\n"
            f"{api_section}\n"
            f"Task:\n{instruction_prompt}\n"
        )

    def _test_prompt(self, instruction_prompt: str, func_name: str) -> str:
        return (
            f"Write a concise `unittest.TestCase` test suite to independently verify `{func_name}` "
            "against ONLY the task specification and starter code below.\n"
            "Requirements:\n"
            "1. Inspect the starter signature, constants, and imports carefully to infer expected parameter types "
            "and calling conventions.\n"
            "2. Write 4 to 5 focused `test_*` methods covering:\n"
            "   - Normal inputs (include any doctest example from the prompt verbatim if provided).\n"
            "   - Exact return types, shapes/lengths, exact required names/labels/values, and numeric precision "
            "(without hiding unrequested rounding or extra formatting).\n"
            "   - Boundary cases and format diversity (e.g., empty or single-element inputs, non-canonical valid "
            "formats such as varied date strings or file:// URIs when format is not restricted by the spec).\n"
            "   - Explicitly specified exceptions and error branches.\n"
            f"3. Assume `{func_name}` is already defined in globals. Do NOT redefine or import `{func_name}`.\n"
            "4. Do NOT call `unittest.main()` or `sys.exit()`.\n"
            "5. Never make real network requests: mock external/network calls with `unittest.mock.patch` "
            "(using minimal realistic mocks), use `tempfile.TemporaryDirectory()` for files, and keep tests fast.\n"
            "6. Assert ONLY requirements explicitly stated or directly implied by the specification and starter code. "
            "Do NOT assert undocumented exact error messages, undocumented plot styles, or unseeded random values.\n"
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
            "The Python solution below failed integrity checks or standalone execution in the target environment.\n"
            "Fix every reported issue while strictly satisfying the task specification and starter signature.\n"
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
        diagnostic_clues: list[str],
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        clue_section = ""
        if diagnostic_clues:
            clue_section = (
                "\nStarter-Code Diagnostic Clues (check whether any unused starter symbol reveals a missed requirement):\n"
                + "\n".join(f"- {c}" for c in diagnostic_clues)
                + "\n"
            )
        return (
            "An independently generated test suite failed when run against the current Python solution.\n"
            "Treat the test suite as potentially flawed. Re-read the task specification word-for-word and inspect "
            "the traceback carefully:\n"
            "- If the solution has a genuine bug, crash, API mismatch, unhandled input format/edge case, missed "
            "specification requirement, unrequested transformation, or overly rigid check on external/mocked objects, "
            "start with `VERDICT: FIX_SOLUTION` and provide the complete corrected solution.\n"
            "- If the solution is already strictly faithful to the specification and the failure is caused solely by "
            "a bug or undocumented assumption in the test suite, start with `VERDICT: TEST_BUG` and return the "
            "original solution unchanged.\n"
            "Never insert test-only mock checks (such as `MagicMock` or `Mock`) into the solution.\n"
            "Format your response as:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n"
            "Brief one-sentence reason.\n"
            "```python\n<complete self-contained solution>\n```\n"
            f"{api_section}"
            f"{clue_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Independent Test Suite:\n```python\n{_truncate_text(test_code, 2800)}\n```\n\n"
            f"Execution Error Output:\n```\n{_truncate_text(error_text, 2200)}\n```\n"
        )

    def _check_standalone(
        self,
        code: str,
        spec: _StarterSpec,
        instruction_prompt: str,
    ) -> tuple[bool, str, list[str]]:
        hard_errors, clues = _check_solution_integrity(code, spec, instruction_prompt)
        if hard_errors:
            return False, "IntegrityError:\n- " + "\n- ".join(hard_errors), clues
        ok, err = run_python_sandbox(_build_standalone_script(code), timeout_sec=10)
        return ok, err, clues

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="InlineContractVerifyHarness",
        )
        api_docs = self._get_api_docs(row)
        spec = _extract_starter_spec(row.instruction_prompt)
        calls_used = 0

        # Call 1: Inline specification-contract decomposition + initial draft
        raw_draft = client.generate(
            self._contract_draft_prompt(row.instruction_prompt, api_docs),
            usage=trace.usage,
        )
        calls_used += 1
        best_sol = _extract_code_safe(raw_draft)
        spec = _extract_starter_spec(row.instruction_prompt, best_sol)

        best_ok, standalone_err, diag_clues = self._check_standalone(
            best_sol, spec, row.instruction_prompt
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
                cand_ok, cand_err, cand_clues = self._check_standalone(
                    cand, spec, row.instruction_prompt
                )
                if cand_ok:
                    best_sol = cand
                    best_ok = True
                    diag_clues = cand_clues
                else:
                    trace.error_history.append(f"[call2_standalone] {cand_err[:500]}")
                    if _is_valid_python(cand) and not _is_valid_python(best_sol):
                        best_sol = cand

        # Call 2 (or 3): Blind independent boundary-aware specification tests
        test_code = ""
        if best_ok and calls_used < self.MAX_CALLS:
            raw_tests = client.generate(
                self._test_prompt(row.instruction_prompt, spec.func_name),
                usage=trace.usage,
            )
            calls_used += 1
            extracted_tests = _extract_code_safe(raw_tests)
            tests_valid, cleaned_tests, test_reason = _sanitize_and_validate_tests(
                extracted_tests, spec.func_name
            )
            if tests_valid:
                test_code = cleaned_tests
            else:
                trace.error_history.append(f"[call{calls_used}_invalid_tests] {test_reason}")

        # Verify solution against independent tests and run regression-safe diagnostic repair on failure
        if best_ok and test_code:
            passed, err = run_python_sandbox(
                _build_test_script(best_sol, test_code),
                timeout_sec=15,
            )
            if not passed:
                trace.error_history.append(f"[verify_initial] {err[:600]}")
                best_score = _parse_test_score(err)
                current_sol = best_sol
                current_err = err
                current_clues = list(diag_clues)

                while calls_used < self.MAX_CALLS:
                    raw_repair = client.generate(
                        self._diagnostic_repair_prompt(
                            row.instruction_prompt,
                            api_docs,
                            current_sol,
                            test_code,
                            current_err,
                            current_clues,
                        ),
                        usage=trace.usage,
                    )
                    calls_used += 1
                    verdict = _parse_verdict(raw_repair)
                    cand_sol = _extract_code_safe(raw_repair)

                    if verdict == "TEST_BUG":
                        if not _is_valid_python(cand_sol) or cand_sol.strip() == best_sol.strip():
                            break

                    cand_ok, cand_standalone_err, cand_clues = self._check_standalone(
                        cand_sol, spec, row.instruction_prompt
                    )
                    if not cand_ok:
                        trace.error_history.append(
                            f"[call{calls_used}_standalone] {cand_standalone_err[:500]}"
                        )
                        current_sol = cand_sol if _is_valid_python(cand_sol) else best_sol
                        current_err = cand_standalone_err
                        current_clues = list(cand_clues)
                        continue

                    cand_passed, cand_err = run_python_sandbox(
                        _build_test_script(cand_sol, test_code),
                        timeout_sec=15,
                    )
                    if cand_passed:
                        best_sol = cand_sol
                        break

                    trace.error_history.append(f"[call{calls_used}_test_fail] {cand_err[:600]}")
                    cand_score = _parse_test_score(cand_err)

                    if cand_score > best_score:
                        best_sol = cand_sol
                        best_score = cand_score

                    if verdict == "TEST_BUG":
                        break

                    current_sol = cand_sol
                    current_err = cand_err
                    current_clues = list(cand_clues)

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace