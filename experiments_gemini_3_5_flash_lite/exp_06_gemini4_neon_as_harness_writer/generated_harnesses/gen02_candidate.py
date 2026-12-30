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

_VERIFICATION_RUNNER_BODY = """
import os
import sys
import tempfile
import traceback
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
    raise RuntimeError("TEST_SUITE_LOAD_ERROR:\\n" + traceback.format_exc())

_cases = []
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

if not _cases:
    for _name, _obj in list(_test_ns.items()):
        if _name.startswith("test_") and callable(_obj) and _name not in _sol_ns:
            _cases.append((_name, "func", _obj, None))

if len(_cases) < 2:
    raise RuntimeError(f"TEST_SUITE_LOAD_ERROR: Insufficient tests loaded ({len(_cases)})")

_executed = 0
_passed = 0
_setup_failures = 0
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
                    _setup_failures += 1
                    _failures.append(
                        f"--- TEST_SETUP_FAIL: {_label} ---\\n" + traceback.format_exc()
                    )
                    continue
                try:
                    getattr(_inst, _mname)()
                    _executed += 1
                    _passed += 1
                except unittest.SkipTest:
                    continue
                except Exception:
                    _executed += 1
                    _failures.append(
                        f"--- FAIL: {_label} ---\\n" + traceback.format_exc()
                    )
            else:
                try:
                    _target()
                    _executed += 1
                    _passed += 1
                except unittest.SkipTest:
                    continue
                except Exception:
                    _executed += 1
                    _failures.append(
                        f"--- FAIL: {_label} ---\\n" + traceback.format_exc()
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
        f"TEST_SUITE_LOAD_ERROR: No tests executed (setup_failures={_setup_failures})\\n"
        + "\\n".join(_failures)
    )

if _failures:
    _summary = (
        f"VERIFICATION_SUMMARY: passed={_passed} executed={_executed} "
        f"total={len(_cases)} setup_failures={_setup_failures}"
    )
    raise AssertionError(_summary + "\\n" + "\\n".join(_failures))

if _executed < 2 or _passed != _executed:
    raise RuntimeError(
        f"TEST_SUITE_LOAD_ERROR: Incomplete verification executed={_executed} passed={_passed}"
    )
"""


class StdlibVerificationRepairHarness(AgenticHarness):
    """Stdlib-grounded verification and regression-safe repair harness.

    Primary intervention:
    Replace fragile pytest-prone verification with an isolated, stdlib-only
    (`unittest.TestCase`) verification pipeline that:
    1. Drafts a clean, specification-faithful solution (Call 1) and checks
       syntax/imports/entrypoint loading in the sandbox (0 calls).
    2. Generates an independent stdlib `unittest.TestCase` suite (Call 2)
       strictly forbidding external test frameworks, covering explicit spec
       requirements/Notes, starter-import-consistent input types, boundary/empty
       cases, and documented exceptions.
    3. Executes tests in isolated namespaces and temp directories, cleanly
       separating test-suite load/setup failures from genuine solution failures
       so broken tests never trigger spurious repairs or corrupt working drafts.
    4. Runs triage-based, monotonic regression-safe repair (Calls 3-4) with
       ANSI-cleaned tracebacks and lazy installed-library introspection.
    """

    MAX_CALLS = 4
    SANDBOX_TIMEOUT_SEC = 15

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="StdlibVerificationRepairHarness",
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

        # Step 1: Initial draft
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

        # Step 3: Independent stdlib unittest verification suite generation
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

        # Step 4: Execute draft against verification suite
        ok, raw_err = self._run_verification(best_solution, test_code)
        if ok:
            trace.final_solution = best_solution
            trace.turns_used = calls_used
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        err = self._clean_error(raw_err)
        if self._is_test_infra_failure(err):
            trace.error_history.append(f"[test_infra_error] {err[:1000]}")
            trace.final_solution = best_solution
            trace.turns_used = calls_used
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        trace.error_history.append(f"[verify_draft] {err[:1000]}")
        best_score = self._score_result(True, False, err, total_tests)
        current_solution = best_solution
        current_err = err

        # Step 5: Triage-based, regression-safe repair loop within remaining budget
        while calls_used < self.MAX_CALLS:
            raw_repair = call_model(
                self._build_repair_prompt(
                    row.instruction_prompt,
                    current_solution,
                    test_code,
                    current_err,
                    get_api_block(),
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
                continue

            cand_ok, cand_raw_err = self._run_verification(candidate, test_code)
            cand_err = self._clean_error(cand_raw_err)
            if not cand_ok and self._is_test_infra_failure(cand_err):
                trace.error_history.append(
                    f"[repair_test_infra_call{calls_used}] {cand_err[:800]}"
                )
                break

            cand_score = self._score_result(True, cand_ok, cand_err, total_tests)
            if cand_score > best_score:
                best_solution = candidate
                best_score = cand_score

            if cand_ok:
                break

            trace.error_history.append(
                f"[repair_verify_fail_call{calls_used}] {cand_err[:1000]}"
            )
            current_solution = candidate
            current_err = cand_err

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
            "Write a complete, self-contained Python solution (including all required imports and starter code) for the task below.\n"
            "Carefully follow every explicit requirement, note, return type, label/title, and documented exception in the specification.\n"
            "Pay close attention to the starter imports, constants, and function signature to infer expected input/output types accurately, handle empty or boundary inputs cleanly, and avoid adding undocumented extra outputs or structure.\n"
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
            "Write a concise, specification-faithful Python verification test suite using ONLY Python's standard library `unittest` (plus task libraries as needed).\n"
            f"{fn_note}\n\n"
            "Define ONE `unittest.TestCase` subclass (e.g., `class TestSolution(unittest.TestCase):`) with 3 to 5 independent `test_*` methods covering ONLY unambiguous requirements from the specification:\n"
            "1. Explicit examples, doctests, Notes, and explicitly required titles/labels/formats/structures.\n"
            "2. Normal valid inputs consistent with the specification and starter imports (e.g., if the starter imports `numpy` without `pandas`, test with `numpy` arrays; if the spec mentions epoch timestamps, test numeric epoch inputs): verify execution succeeds, return types/tuple arity/shapes/lengths match, and core invariants hold.\n"
            "3. Realistic boundary and edge cases (e.g., empty lists/DataFrames/texts, single-element or single-cluster cases, varied valid input formats when format is unrestricted).\n"
            "4. Explicitly documented exceptions using `with self.assertRaises(ExpectedException): ...`.\n\n"
            "Strict rules (CRITICAL):\n"
            "- NEVER import `pytest` or any third-party test framework. Use `unittest` ONLY.\n"
            "- Include all imports needed by your tests (`import unittest`, etc.).\n"
            "- Do NOT call `unittest.main()`.\n"
            "- Do NOT assert undocumented details (exact plot titles/colors/styles unless stated, exact undocumented dict/column names, exact exception message wording, exact unseeded random values, or rigid mock kwargs like `assert_called_once_with`).\n"
            "- Keep the entire suite fast (< 2 seconds total): use small datasets, few epochs/iterations, short durations (0.2-0.5s for servers/timers), and local files in the current working directory (each test runs in an isolated temporary directory).\n"
            "- Mock external network/SMTP/interactive calls with `unittest.mock` so tests never hang or require network access.\n\n"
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
    ) -> str:
        return (
            "Your Python solution failed one or more checks in an independently generated `unittest` verification suite in the actual runtime environment.\n"
            "Generated self-tests can occasionally contain bugs or overly strict assumptions, whereas runtime crashes, library/version incompatibilities, unhandled edge cases, timeouts, missing documented exceptions, and explicit specification violations in `<solution>` are genuine bugs.\n\n"
            "Instructions:\n"
            "1. Carefully compare the TASK SPECIFICATION, CURRENT SOLUTION, VERIFICATION TESTS, and FAILURE TRACEBACK.\n"
            "2. Classify each failure as either:\n"
            "   (A) A genuine bug in `<solution>` (crash/exception in `<solution>`, timeout, wrong return type/structure, violated explicit requirement/Note/title/label, wrong input type handling, or unhandled boundary/empty/format edge case).\n"
            "   (B) A flawed or overly strict test in `<tests>` (asserting an undocumented detail, buggy test logic, or overly rigid mock check).\n"
            "3. If and ONLY if EVERY failure is category (B) and the current solution already strictly satisfies the specification, respond with ONLY the single word: KEEP_SOLUTION\n"
            "4. If ANY failure is category (A), fix ONLY the genuine solution bugs while remaining strictly faithful to the TASK SPECIFICATION (do not distort the solution to match a flawed test assumption), and return ONLY one complete, self-contained ```python ... ``` code block.\n\n"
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
                    root = alias.name.split(".")[0]
                    if root in _FORBIDDEN_TEST_IMPORTS:
                        return False, 0, f"Forbidden test import: {root}"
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

        # Identify unittest.TestCase subclasses (including transitive local subclasses)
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

        func_names: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                req_pos = len(node.args.args) - len(node.args.defaults)
                req_kw = sum(1 for d in node.args.kw_defaults if d is None)
                if req_pos == 0 and req_kw == 0 and cls._is_non_trivial_body(node.body):
                    func_names.add(node.name)

        if len(func_names) >= 2:
            return True, len(func_names), ""

        return (
            False,
            0,
            f"Insufficient valid tests (methods={method_count}, funcs={len(func_names)})",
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
    def _is_test_infra_failure(err: str) -> bool:
        if not err:
            return True
        if "TEST_SUITE_LOAD_ERROR:" in err:
            return True
        m = re.search(
            r"VERIFICATION_SUMMARY:\s*passed=(\d+)\s+executed=(\d+)\s+total=(\d+)\s+setup_failures=(\d+)",
            err,
        )
        if m:
            passed, executed, _total, setup_failures = (int(g) for g in m.groups())
            if (
                setup_failures > 0
                and passed == executed
                and 'File "<solution>"' not in err
            ):
                return True
        return False

    @staticmethod
    def _score_result(
        load_ok: bool, verify_ok: bool, err: str, total_tests: int
    ) -> tuple[int, int, int, int]:
        if verify_ok:
            return (1, 1, total_tests, 1)
        passed = 0
        m = re.search(
            r"VERIFICATION_SUMMARY:\s*passed=(\d+)\s+executed=(\d+)\s+total=(\d+)",
            err or "",
        )
        if m:
            passed = int(m.group(1))
        no_solution_crash = (
            0
            if (
                'File "<solution>"' in (err or "")
                or "TimeoutError" in (err or "")
            )
            else 1
        )
        return (1 if load_ok else 0, 0, passed, no_solution_crash)