import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_FORBIDDEN_TEST_IMPORTS = frozenset({"pytest", "nose", "nose2", "hypothesis"})

_VERIFICATION_RUNNER_BODY = r"""
import os
import sys
import tempfile
import traceback
import types
import unittest

os.environ.setdefault("MPLBACKEND", "Agg")

_sol_ns = {"__name__": "__solution__"}
exec(compile(_sol_src, "<solution>", "exec"), _sol_ns)

_test_ns = {"__name__": "__tests__"}
for _k, _v in _sol_ns.items():
    if not _k.startswith("__"):
        _test_ns[_k] = _v

try:
    exec(compile(_test_src, "<tests>", "exec"), _test_ns)
except Exception:
    raise RuntimeError("TEST_SUITE_LOAD_ERROR:\n" + traceback.format_exc())

_cases = []
for _name, _obj in list(_test_ns.items()):
    if _name.startswith("test_") and callable(_obj) and _name not in _sol_ns:
        _cases.append((_name, "func", _obj, None))

if not _cases:
    for _name, _obj in list(_test_ns.items()):
        if (
            isinstance(_obj, type)
            and issubclass(_obj, unittest.TestCase)
            and _obj is not unittest.TestCase
            and getattr(_obj, "__module__", None) != "unittest.case"
        ):
            for _m in sorted(dir(_obj)):
                if _m.startswith("test_") and callable(getattr(_obj, _m)):
                    _cases.append((f"{_name}.{_m}", "method", _obj, _m))

if len(_cases) < 2:
    raise RuntimeError(f"TEST_SUITE_LOAD_ERROR: Insufficient tests loaded ({len(_cases)})")


def _format_solution_locals(_exc):
    try:
        _tb = _exc.__traceback__
        _last_frame = None
        while _tb is not None:
            if _tb.tb_frame.f_code.co_filename == "<solution>":
                _last_frame = _tb.tb_frame
            _tb = _tb.tb_next
        if _last_frame is None:
            return ""
        _parts = []
        for _lk, _lv in list(_last_frame.f_locals.items()):
            if _lk.startswith("__") or callable(_lv) or isinstance(_lv, types.ModuleType):
                continue
            try:
                _tname = type(_lv).__name__
                _meta = ""
                if hasattr(_lv, "shape") and hasattr(_lv, "dtype"):
                    _meta = f"[shape={_lv.shape}, dtype={_lv.dtype}]"
                _rep = " ".join(repr(_lv).split())
                if len(_rep) > 80:
                    _rep = _rep[:77] + "..."
                _parts.append(f"{_lk} ({_tname}{_meta}) = {_rep}")
            except Exception:
                continue
            if len(_parts) >= 6:
                break
        if _parts:
            return "SOLUTION_LOCALS: " + "; ".join(_parts) + "\n"
    except Exception:
        pass
    return ""


def _classify_exception(_exc):
    _frames = traceback.extract_tb(_exc.__traceback__)
    if any(_f.filename == "<solution>" for _f in _frames):
        return "SOLUTION_CRASH"
    if isinstance(_exc, AssertionError):
        return "ASSERTION_FAIL"
    if isinstance(
        _exc,
        (NameError, ImportError, ModuleNotFoundError, SyntaxError, UnboundLocalError),
    ):
        return "TEST_BUG"
    return "ASSERTION_FAIL"


_executed = 0
_passed = 0
_solution_crashes = 0
_assertion_fails = 0
_test_bugs = 0
_setup_fails = 0
_failures = []
_orig_cwd = os.getcwd()

for _label, _kind, _target, _mname in _cases:
    with tempfile.TemporaryDirectory() as _td:
        os.chdir(_td)
        _inst = None
        _ran_setup_class = False
        try:
            if _kind == "method":
                try:
                    _target.setUpClass()
                    _ran_setup_class = True
                    _inst = _target(_mname)
                    _inst.setUp()
                except unittest.SkipTest:
                    continue
                except Exception:
                    _setup_fails += 1
                    _failures.append(
                        f"--- TEST_SETUP_FAIL: {_label} ---\n" + traceback.format_exc()
                    )
                    continue
                try:
                    getattr(_inst, _mname)()
                    _executed += 1
                    _passed += 1
                except unittest.SkipTest:
                    continue
                except Exception as _exc:
                    _executed += 1
                    _cat = _classify_exception(_exc)
                    if _cat == "SOLUTION_CRASH":
                        _solution_crashes += 1
                        _loc = _format_solution_locals(_exc)
                    elif _cat == "TEST_BUG":
                        _test_bugs += 1
                        _loc = ""
                    else:
                        _assertion_fails += 1
                        _loc = ""
                    _failures.append(
                        f"--- {_cat}: {_label} ---\n{_loc}" + traceback.format_exc()
                    )
            else:
                try:
                    _target()
                    _executed += 1
                    _passed += 1
                except unittest.SkipTest:
                    continue
                except Exception as _exc:
                    _executed += 1
                    _cat = _classify_exception(_exc)
                    if _cat == "SOLUTION_CRASH":
                        _solution_crashes += 1
                        _loc = _format_solution_locals(_exc)
                    elif _cat == "TEST_BUG":
                        _test_bugs += 1
                        _loc = ""
                    else:
                        _assertion_fails += 1
                        _loc = ""
                    _failures.append(
                        f"--- {_cat}: {_label} ---\n{_loc}" + traceback.format_exc()
                    )
        finally:
            if _inst is not None:
                try:
                    _inst.tearDown()
                except Exception:
                    pass
                try:
                    _inst.doCleanups()
                except Exception:
                    pass
            if _kind == "method" and _ran_setup_class:
                try:
                    _target.tearDownClass()
                except Exception:
                    pass
                try:
                    _target.doClassCleanups()
                except Exception:
                    pass
            os.chdir(_orig_cwd)
            if "matplotlib.pyplot" in sys.modules:
                try:
                    sys.modules["matplotlib.pyplot"].close("all")
                except Exception:
                    pass

if _executed == 0:
    raise RuntimeError(
        f"TEST_SUITE_LOAD_ERROR: No tests executed (setup_fails={_setup_fails})\n"
        + "\n".join(_failures)
    )

if _failures:
    _summary = (
        f"VERIFICATION_SUMMARY: passed={_passed} executed={_executed} "
        f"total={len(_cases)} solution_crashes={_solution_crashes} "
        f"assertion_fails={_assertion_fails} test_bugs={_test_bugs} "
        f"setup_fails={_setup_fails}"
    )
    raise AssertionError(_summary + "\n" + "\n".join(_failures))

if _executed < 2 or _passed != _executed:
    raise RuntimeError(
        f"TEST_SUITE_LOAD_ERROR: Incomplete verification executed={_executed} passed={_passed}"
    )
"""


class GatedVerificationRepairHarness(AgenticHarness):
    """Stdlib verification with failure-class-gated, regression-safe repair.

    Primary intervention:
    Replace fragile pytest-prone verification and indiscriminate repair with
    stdlib-only verification plus execution-grounded failure-class gating:
    1. Draft a concise, specification-faithful solution (Call 1) and verify
       syntax/imports/entrypoint loading in the sandbox (0 calls).
    2. Generate a lightweight stdlib-only verification suite (Call 2, forbidding
       pytest/third-party test runners and undocumented assertions) executed in
       isolated namespaces and temporary directories.
    3. Classify verification failures from actual traceback frames into:
       - Test infrastructure / test-only bugs -> preserve initial solution (0 repair calls).
       - Objective solution crashes or timeouts (with compact `<solution>` locals)
         -> targeted repair with lazy installed-library introspection (up to 2 calls).
       - Assertion-only failures (no solution crash/timeout) -> at most 1 skeptical,
         specification-first triage call allowing KEEP_SOLUTION and strict monotonic
         regression gating so flawed self-tests never corrupt working drafts.
    """

    MAX_CALLS = 4
    SANDBOX_TIMEOUT_SEC = 15

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="GatedVerificationRepairHarness",
        )
        calls_used = 0
        target_func = self._extract_target_func(row.instruction_prompt)
        api_block_cache: list[str | None] = [None]

        def call_model(prompt: str) -> str:
            nonlocal calls_used
            if calls_used >= self.MAX_CALLS:
                return ""
            calls_used += 1
            return client.generate(prompt, usage=trace.usage)

        def get_api_block() -> str:
            if api_block_cache[0] is None:
                api_block_cache[0] = self._build_api_block(row)
            return api_block_cache[0]

        # Step 1: Clean initial draft
        raw_draft = call_model(self._build_draft_prompt(row.instruction_prompt))
        best_solution = extract_python_code(raw_draft).strip()

        # Step 2: Free syntax / import / entrypoint load verification
        load_ok, load_err = self._check_load(best_solution, target_func)
        if not load_ok:
            clean_load_err = self._clean_error(load_err)
            trace.error_history.append(f"[load_check] {clean_load_err[:800]}")
            if calls_used < self.MAX_CALLS:
                raw_fix = call_model(
                    self._build_load_repair_prompt(
                        row.instruction_prompt,
                        best_solution,
                        clean_load_err,
                        get_api_block(),
                    )
                )
                fixed = extract_python_code(raw_fix).strip()
                if fixed:
                    fixed_ok, fixed_err = self._check_load(fixed, target_func)
                    if fixed_ok:
                        best_solution = fixed
                        load_ok = True
                    else:
                        trace.error_history.append(
                            f"[load_repair] {self._clean_error(fixed_err)[:800]}"
                        )
                        if not best_solution:
                            best_solution = fixed

        if not load_ok or calls_used >= self.MAX_CALLS:
            trace.final_solution = best_solution
            trace.turns_used = calls_used
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        # Step 3: Independent stdlib verification suite generation
        raw_tests = call_model(
            self._build_test_prompt(row.instruction_prompt, target_func)
        )
        test_code = extract_python_code(raw_tests).strip()
        tests_valid, total_tests, test_invalid_reason = self._validate_test_code(
            test_code, target_func
        )
        if not tests_valid:
            trace.error_history.append(f"[test_gen_invalid] {test_invalid_reason}")
            trace.final_solution = best_solution
            trace.turns_used = calls_used
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        # Step 4: Execute draft against verification suite and classify failure
        ok, raw_err = self._run_verification(best_solution, test_code)
        if ok:
            trace.final_solution = best_solution
            trace.turns_used = calls_used
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        err = self._clean_error(raw_err)
        failure_class = self._classify_run_failure(err)
        if failure_class == "test_infra":
            trace.error_history.append(f"[test_infra_error] {err[:1000]}")
            trace.final_solution = best_solution
            trace.turns_used = calls_used
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        trace.error_history.append(f"[verify_draft:{failure_class}] {err[:1000]}")
        best_score = self._score_result(True, False, err, total_tests)
        current_solution = best_solution
        current_err = err
        current_class = failure_class

        # Gate repair budget by failure class:
        # - Objective crashes/timeouts get up to remaining budget (2 calls).
        # - Assertion-only failures get at most 1 skeptical triage call.
        max_repair_calls = (
            self.MAX_CALLS - calls_used if current_class == "objective" else 1
        )
        repair_attempts = 0

        # Step 5: Failure-class-gated, monotonic regression-safe repair
        while calls_used < self.MAX_CALLS and repair_attempts < max_repair_calls:
            repair_attempts += 1
            raw_repair = call_model(
                self._build_repair_prompt(
                    row.instruction_prompt,
                    current_solution,
                    test_code,
                    current_err,
                    get_api_block(),
                    is_objective=(current_class == "objective"),
                )
            )
            if self._is_keep_solution(raw_repair):
                break

            candidate = extract_python_code(raw_repair).strip()
            if not candidate or candidate == current_solution:
                break

            cand_load_ok, cand_load_err = self._check_load(candidate, target_func)
            if not cand_load_ok:
                clean_cand_load_err = self._clean_error(cand_load_err)
                trace.error_history.append(
                    f"[repair_load_fail_call{calls_used}] {clean_cand_load_err[:800]}"
                )
                current_solution = candidate
                current_err = clean_cand_load_err
                current_class = "objective"
                continue

            cand_ok, cand_raw_err = self._run_verification(candidate, test_code)
            cand_err = self._clean_error(cand_raw_err)
            if not cand_ok:
                cand_class = self._classify_run_failure(cand_err)
                if cand_class == "test_infra":
                    trace.error_history.append(
                        f"[repair_test_infra_call{calls_used}] {cand_err[:800]}"
                    )
                    break
            else:
                cand_class = "pass"

            cand_score = self._score_result(True, cand_ok, cand_err, total_tests)
            if cand_score > best_score:
                best_solution = candidate
                best_score = cand_score

            if cand_ok:
                break

            trace.error_history.append(
                f"[repair_verify_fail_call{calls_used}:{cand_class}] {cand_err[:1000]}"
            )
            current_solution = candidate
            current_err = cand_err
            current_class = cand_class

            # If an objective crash was fixed and only assertions remain, allow at most
            # one conservative check if budget remains, otherwise stop.
            if current_class == "assertion_only" and repair_attempts >= 1:
                if best_score[2] == 1:
                    break

        trace.final_solution = best_solution
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace

    @staticmethod
    def _clean_error(err: str) -> str:
        return _ANSI_RE.sub("", err or "").strip()

    @staticmethod
    def _extract_target_func(instruction_prompt: str) -> str | None:
        matches = re.findall(
            r"^\s*def\s+([A-Za-z_]\w*)\s*\(", instruction_prompt, re.MULTILINE
        )
        return matches[-1] if matches else None

    @staticmethod
    def _build_api_block(row: DataSetRow) -> str:
        libs = parse_libs_field(row.libs)
        if not libs:
            return ""
        try:
            info = introspect_libs(row.libs, row.instruction_prompt)
        except Exception:
            return ""
        info = (info or "").strip()
        if not info:
            return ""
        if len(info) > 3000:
            info = info[:3000] + "\n... [truncated]"
        return (
            "INSTALLED LIBRARY SIGNATURES (ACTUAL RUNTIME ENVIRONMENT):\n"
            f"```\n{info}\n```\n\n"
        )

    @staticmethod
    def _build_draft_prompt(instruction_prompt: str) -> str:
        return (
            "Write a complete, self-contained Python solution (with all required imports) for the task below.\n"
            "Carefully satisfy every requirement, parameter type, return type, and documented exception in the specification.\n"
            "Return ONLY one ```python ... ``` code block.\n\n"
            f"{instruction_prompt}\n"
        )

    @staticmethod
    def _build_test_prompt(instruction_prompt: str, target_func: str | None) -> str:
        fn_note = (
            f"The target function `{target_func}` (and any starter classes/constants) are already defined in the global namespace. "
            f"Do NOT define or reimplement `{target_func}`."
            if target_func
            else "The solution code is already executed before your tests. Do NOT reimplement it."
        )
        return (
            "Write a concise, specification-faithful Python verification test suite using ONLY Python's standard library (plus task libraries as needed).\n"
            f"{fn_note}\n\n"
            "Write 3 to 5 independent top-level functions named `test_*` (taking no arguments) using plain `assert` and `try/except`:\n"
            "1. Explicit examples/doctests and unambiguous requirements from the specification (including explicitly stated titles, labels, formats, and Notes).\n"
            "2. Normal valid inputs consistent with BOTH the specification and the starter imports (e.g., if starter imports `numpy` without `pandas`, test with `numpy` arrays; if the spec mentions epoch timestamps, test numeric epoch inputs): verify execution succeeds without crashing and return types, tuple arity, shapes, and core invariants match.\n"
            "3. Realistic boundary/edge inputs (e.g., empty lists/DataFrames/texts, single-element inputs, varied valid input formats when format is unspecified) to catch runtime crashes.\n"
            "4. Explicitly documented exceptions ONLY: if and ONLY if the specification explicitly names an exception to raise, verify it with `try: ... except ExpectedError: pass else: raise AssertionError(...)`.\n\n"
            "Strict anti-false-positive rules (CRITICAL):\n"
            "- NEVER import `pytest` or any third-party test framework. Use standard Python `assert` and `try/except` ONLY.\n"
            "- Include all imports needed by your tests.\n"
            "- Do NOT test for exceptions that are not explicitly mentioned in the specification.\n"
            "- Do NOT assert undocumented details (exact plot titles/colors/styles unless stated, exact undocumented dict/column names, exact exception messages, unseeded random values, or rigid mock signatures like `assert_called_once_with` on optional kwargs).\n"
            "- Keep all tests fast (< 2 seconds total): use small datasets, few epochs/iterations, short durations (0.2-0.5s for servers/timers), and local files in the current working directory (each test runs in an isolated temporary directory).\n"
            "- Mock external network/SMTP/interactive calls with `unittest.mock` so tests never hang or require network access.\n"
            "- Do NOT call `unittest.main()`.\n\n"
            "Return ONLY one ```python ... ``` code block.\n\n"
            f"TASK SPECIFICATION:\n{instruction_prompt}\n"
        )

    @staticmethod
    def _build_load_repair_prompt(
        instruction_prompt: str,
        current_solution: str,
        error_text: str,
        api_block: str,
    ) -> str:
        return (
            "Your Python solution failed to compile or load in the target Python environment.\n"
            "Fix the error and return ONLY one complete, self-contained ```python ... ``` code block.\n\n"
            f"TASK SPECIFICATION:\n{instruction_prompt}\n\n"
            f"{api_block}"
            f"CURRENT SOLUTION:\n```python\n{current_solution}\n```\n\n"
            f"ERROR:\n```\n{error_text[:2500]}\n```\n"
        )

    @staticmethod
    def _build_repair_prompt(
        instruction_prompt: str,
        current_solution: str,
        test_code: str,
        error_text: str,
        api_block: str,
        is_objective: bool,
    ) -> str:
        if is_objective:
            guidance = (
                "Your Python solution crashed at runtime or timed out while executing against an independently generated verification suite in the actual runtime environment.\n"
                "Runtime crashes inside `<solution>`, library/dtype incompatibilities, unhandled boundary/empty inputs, input-type mismatches, and timeouts are high-confidence bugs.\n\n"
                "Instructions:\n"
                "1. Inspect the FAILURE TRACEBACK (including any `SOLUTION_LOCALS` types/dtypes), INSTALLED LIBRARY SIGNATURES, CURRENT SOLUTION, and TASK SPECIFICATION.\n"
                "2. Fix the genuine bug(s) in `<solution>` cleanly while preserving all working behavior and remaining strictly faithful to the specification (avoid adding unnecessary extra checks that could break mocked tests).\n"
                "3. If and ONLY if EVERY failure was caused solely by the test passing clearly invalid arguments that violate the specification, respond with ONLY the single word: KEEP_SOLUTION\n"
                "4. Otherwise, return ONLY one complete, self-contained ```python ... ``` code block with the repaired solution.\n\n"
            )
        else:
            guidance = (
                "Your Python solution executed without crashing or timing out, but one or more self-test assertions failed.\n"
                "IMPORTANT: Generated self-tests frequently contain overly strict or undocumented assumptions. Do NOT distort a working solution to satisfy a flawed test.\n\n"
                "Instructions:\n"
                "1. Check each failing assertion word-for-word against the TASK SPECIFICATION.\n"
                "2. Respond with ONLY the single word `KEEP_SOLUTION` if EVERY failing assertion tests an undocumented detail (undocumented exception, undocumented dict/column name, undocumented format/title/encoding, rigid mock kwargs, or test logic bug) and CURRENT SOLUTION already satisfies the specification.\n"
                "3. ONLY if a failing assertion reveals an unambiguous violation of an EXPLICIT requirement, return type/structure, Note, title/label, or explicitly documented exception in the TASK SPECIFICATION, fix ONLY that genuine violation and return ONLY one complete, self-contained ```python ... ``` code block.\n\n"
            )

        return (
            f"{guidance}"
            f"TASK SPECIFICATION:\n{instruction_prompt}\n\n"
            f"{api_block}"
            f"CURRENT SOLUTION:\n```python\n{current_solution}\n```\n\n"
            f"VERIFICATION TESTS:\n```python\n{test_code}\n```\n\n"
            f"FAILURE TRACEBACK:\n```\n{error_text[:3000]}\n```\n"
        )

    @staticmethod
    def _is_keep_solution(raw: str) -> bool:
        stripped = (raw or "").strip()
        if not stripped:
            return True
        return (
            "KEEP_SOLUTION" in stripped
            and "def " not in stripped
            and "class " not in stripped
        )

    @staticmethod
    def _is_non_trivial_body(body: list[ast.stmt]) -> bool:
        stmts = list(body)
        if (
            stmts
            and isinstance(stmts[0], ast.Expr)
            and isinstance(stmts[0].value, ast.Constant)
            and isinstance(stmts[0].value.value, str)
        ):
            stmts = stmts[1:]
        return any(not isinstance(s, ast.Pass) for s in stmts)

    @classmethod
    def _validate_test_code(
        cls, test_code: str, target_func: str | None
    ) -> tuple[bool, int, str]:
        if not test_code:
            return False, 0, "Empty test suite"
        try:
            tree = ast.parse(test_code)
        except SyntaxError as exc:
            return False, 0, f"SyntaxError in tests: {exc}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in _FORBIDDEN_TEST_IMPORTS:
                        return False, 0, f"Forbidden test import: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in _FORBIDDEN_TEST_IMPORTS:
                    return False, 0, f"Forbidden test import: {root}"

        if target_func:
            redefined = any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == target_func
                for node in tree.body
            )
            if redefined:
                return False, 0, f"Tests redefined target function {target_func}"
            references_target = any(
                isinstance(node, ast.Name) and node.id == target_func
                for node in ast.walk(tree)
            )
            if not references_target:
                return False, 0, f"Tests do not reference {target_func}"

        func_names: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                req_pos = len(node.args.args) - len(node.args.defaults)
                req_kw = sum(1 for d in node.args.kw_defaults if d is None)
                if req_pos == 0 and req_kw == 0 and cls._is_non_trivial_body(node.body):
                    func_names.add(node.name)

        if len(func_names) >= 2:
            return True, len(func_names), ""

        # Fallback support if the model emitted a unittest.TestCase subclass
        testcase_classes: set[str] = set()
        class_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        changed = True
        while changed:
            changed = False
            for cnode in class_nodes:
                if cnode.name in testcase_classes:
                    continue
                for base in cnode.bases:
                    if (
                        isinstance(base, ast.Name)
                        and (base.id == "TestCase" or base.id in testcase_classes)
                    ) or (isinstance(base, ast.Attribute) and base.attr == "TestCase"):
                        testcase_classes.add(cnode.name)
                        changed = True
                        break

        method_count = 0
        for cnode in class_nodes:
            if cnode.name not in testcase_classes:
                continue
            seen_methods: set[str] = set()
            for item in cnode.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("test_"):
                    req_pos = len(item.args.args) - len(item.args.defaults)
                    req_kw = sum(1 for d in item.args.kw_defaults if d is None)
                    if req_pos <= 1 and req_kw == 0 and cls._is_non_trivial_body(item.body):
                        seen_methods.add(item.name)
            method_count += len(seen_methods)

        if method_count >= 2:
            return True, method_count, ""

        return (
            False,
            0,
            f"Insufficient valid tests (funcs={len(func_names)}, methods={method_count})",
        )

    def _check_load(
        self, solution_code: str, target_func: str | None
    ) -> tuple[bool, str]:
        if not solution_code.strip():
            return False, "Empty solution code"
        try:
            ast.parse(solution_code)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"

        check_target = (
            f'assert {target_func!r} in _ns and callable(_ns[{target_func!r}]), '
            f'"Expected callable {target_func}"'
            if target_func
            else ""
        )
        runner = (
            "import os\n"
            'os.environ.setdefault("MPLBACKEND", "Agg")\n'
            f"_sol_src = {solution_code!r}\n"
            '_ns = {"__name__": "__solution__"}\n'
            'exec(compile(_sol_src, "<solution>", "exec"), _ns)\n'
            f"{check_target}\n"
        )
        return run_python_sandbox(runner, timeout_sec=self.SANDBOX_TIMEOUT_SEC)

    def _run_verification(
        self, solution_code: str, test_code: str
    ) -> tuple[bool, str]:
        runner = (
            f"_sol_src = {solution_code!r}\n"
            f"_test_src = {test_code!r}\n"
            + _VERIFICATION_RUNNER_BODY
        )
        return run_python_sandbox(runner, timeout_sec=self.SANDBOX_TIMEOUT_SEC)

    @staticmethod
    def _parse_summary(err: str) -> dict[str, int] | None:
        m = re.search(
            r"VERIFICATION_SUMMARY:\s*passed=(\d+)\s+executed=(\d+)\s+total=(\d+)\s+"
            r"solution_crashes=(\d+)\s+assertion_fails=(\d+)\s+test_bugs=(\d+)\s+setup_fails=(\d+)",
            err or "",
        )
        if not m:
            return None
        keys = (
            "passed",
            "executed",
            "total",
            "solution_crashes",
            "assertion_fails",
            "test_bugs",
            "setup_fails",
        )
        return {k: int(v) for k, v in zip(keys, m.groups())}

    @classmethod
    def _classify_run_failure(cls, err: str) -> str:
        if not err or "TEST_SUITE_LOAD_ERROR:" in err:
            return "test_infra"
        if "TimeoutError" in err:
            return "objective"
        summary = cls._parse_summary(err)
        if summary is not None:
            if summary["solution_crashes"] > 0:
                return "objective"
            if summary["assertion_fails"] > 0:
                return "assertion_only"
            return "test_infra"
        if 'File "<solution>"' in err:
            return "objective"
        return "test_infra"

    @classmethod
    def _score_result(
        cls, load_ok: bool, verify_ok: bool, err: str, total_tests: int
    ) -> tuple[int, int, int, int]:
        if verify_ok:
            return (1, 1, 1, total_tests)
        summary = cls._parse_summary(err)
        passed = summary["passed"] if summary else 0
        has_objective = (
            "TimeoutError" in (err or "")
            or (summary is not None and summary["solution_crashes"] > 0)
            or (summary is None and 'File "<solution>"' in (err or ""))
        )
        no_objective_failure = 0 if has_objective else 1
        return (1 if load_ok else 0, 0, no_objective_failure, passed)