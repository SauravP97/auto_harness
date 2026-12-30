import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class VerificationRepairHarness(AgenticHarness):
    """Execution-grounded verification and regression-safe repair harness.

    Strategy:
    1. Draft a clean, self-contained solution from the specification (Call 1).
    2. Verify syntax, imports, and entrypoint loading in the real sandbox (0 calls).
    3. Generate an independent, specification-faithful verification suite (Call 2)
       covering prompt examples, normal behavior, edge cases, and documented errors.
    4. Execute the solution against the suite in isolated temp directories.
       If all checks pass, preserve the initial solution untouched.
    5. On failure, run regression-safe diagnosis & repair (Calls 3-4) with actual
       tracebacks and lazy installed-library introspection, allowing KEEP_SOLUTION
       when a test assumption is faulty and enforcing a monotonic regression gate.
    """

    MAX_CALLS = 4
    SANDBOX_TIMEOUT_SEC = 15

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="VerificationRepairHarness",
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
            trace.error_history.append(f"[load_check] {load_err[:800]}")
            if calls_used < self.MAX_CALLS:
                raw_fix = call_model(
                    self._build_load_repair_prompt(
                        row.instruction_prompt, best_solution, load_err, get_api_block()
                    )
                )
                fixed = extract_python_code(raw_fix).strip()
                if fixed:
                    fixed_ok, fixed_err = self._check_load(fixed, target_func)
                    if fixed_ok:
                        best_solution = fixed
                        load_ok = True
                    else:
                        trace.error_history.append(f"[load_repair] {fixed_err[:800]}")
                        # Prefer syntactically valid code if initial draft was empty
                        if not best_solution:
                            best_solution = fixed

        if not load_ok or calls_used >= self.MAX_CALLS:
            trace.final_solution = best_solution
            trace.turns_used = calls_used
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        # Step 3: Independent specification-based test generation
        raw_tests = call_model(
            self._build_test_prompt(row.instruction_prompt, target_func)
        )
        test_code = extract_python_code(raw_tests).strip()
        tests_valid, test_names, test_invalid_reason = self._validate_test_code(
            test_code, target_func
        )
        if not tests_valid:
            trace.error_history.append(f"[test_gen_invalid] {test_invalid_reason}")
            trace.final_solution = best_solution
            trace.turns_used = calls_used
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        # Step 4: Execute draft against verification suite
        ok, err = self._run_verification(best_solution, test_code, test_names)
        if ok:
            trace.final_solution = best_solution
            trace.turns_used = calls_used
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        trace.error_history.append(f"[verify_draft] {err[:1000]}")
        best_score = self._score_result(True, ok, err, len(test_names))
        current_solution = best_solution
        current_err = err

        # Step 5: Regression-safe diagnosis and repair loop within remaining budget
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
                trace.error_history.append(
                    f"[repair_load_fail_call{calls_used}] {cand_load_err[:800]}"
                )
                current_solution = candidate
                current_err = cand_load_err
                continue

            cand_ok, cand_err = self._run_verification(candidate, test_code, test_names)
            cand_score = self._score_result(True, cand_ok, cand_err, len(test_names))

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
            f"The target function `{target_func}` is already defined in the global namespace. "
            f"Do NOT define or reimplement `{target_func}`."
            if target_func
            else "The solution code is already executed before your tests. Do NOT reimplement it."
        )
        return (
            "Write a concise, specification-faithful Python verification test suite for the task below.\n"
            f"{fn_note}\n\n"
            "Write 3 to 5 independent top-level test functions named `test_*` (taking no arguments) covering ONLY unambiguous requirements from the specification:\n"
            "1. Any explicit usage examples or doctests present in the specification.\n"
            "2. Normal valid inputs: verify execution succeeds without error, return types/structures/shapes/lengths match the specification, and core invariants hold.\n"
            "3. Realistic edge cases and boundary inputs (e.g., empty inputs/DataFrames, single-element inputs, varied valid input formats when format is unrestricted).\n"
            "4. Explicitly documented exceptions (verify the stated exception types are raised on invalid inputs).\n\n"
            "Strict rules to avoid false positives:\n"
            "- Include all imports needed by your tests.\n"
            "- Do NOT assert undocumented details (exact plot titles/colors/styles unless specified, exact unseeded random outputs, exact wording of messages).\n"
            "- Keep all tests fast (< 3 seconds total): use small inputs, short durations (0.5-1s for servers/timers), and local files in the current working directory (each test runs in an isolated temporary directory).\n"
            "- Mock external network/SMTP/interactive calls with `unittest.mock` so tests never hang or require network access.\n"
            "- Do NOT call `unittest.main()` and do NOT silence assertion failures with broad try/except.\n\n"
            "Return ONLY one ```python ... ``` code block containing imports and `test_*` functions.\n\n"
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
            "Your Python solution was tested against an independently generated verification suite in the actual runtime environment and failed.\n"
            "Note: generated self-tests can occasionally contain bugs or overly strict assumptions, whereas runtime crashes, library/version incompatibilities, unhandled edge cases, timeouts, and specification violations in `<solution>` are genuine bugs.\n\n"
            "Instructions:\n"
            "1. Compare the TASK SPECIFICATION, CURRENT SOLUTION, VERIFICATION TESTS, and FAILURE TRACEBACK carefully.\n"
            "2. If any failure reveals a genuine bug, API/dtype incompatibility, edge-case crash, timeout, or specification violation in `<solution>`, fix it completely while preserving all working behavior.\n"
            "3. If and ONLY if the current solution already strictly satisfies the specification and EVERY failure is solely due to a flawed test assumption or test bug, respond with ONLY the single word: KEEP_SOLUTION\n"
            "4. Otherwise, return ONLY one complete, self-contained ```python ... ``` code block with the repaired solution.\n\n"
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
    def _validate_test_code(
        test_code: str, target_func: str | None
    ) -> tuple[bool, list[str], str]:
        if not test_code:
            return False, [], "Empty test suite"
        try:
            tree = ast.parse(test_code)
        except SyntaxError as exc:
            return False, [], f"SyntaxError in tests: {exc}"

        raw_test_names = [
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        ]
        test_names = list(dict.fromkeys(raw_test_names))
        if len(test_names) < 2:
            return False, [], f"Insufficient test functions ({len(test_names)})"

        if target_func:
            redefined = any(
                isinstance(node, ast.FunctionDef) and node.name == target_func
                for node in tree.body
            )
            if redefined:
                return False, [], f"Tests redefined target function {target_func}"
            references_target = any(
                isinstance(node, ast.Name) and node.id == target_func
                for node in ast.walk(tree)
            )
            if not references_target:
                return False, [], f"Tests do not reference {target_func}"

        return True, test_names, ""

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
        self, solution_code: str, test_code: str, test_names: list[str]
    ) -> tuple[bool, str]:
        runner = (
            "import os, sys, tempfile, traceback\n"
            'os.environ.setdefault("MPLBACKEND", "Agg")\n'
            f"_sol_src = {solution_code!r}\n"
            f"_test_src = {test_code!r}\n"
            f"_test_names = {test_names!r}\n"
            '_ns = {"__name__": "__solution__"}\n'
            'exec(compile(_sol_src, "<solution>", "exec"), _ns)\n'
            'exec(compile(_test_src, "<tests>", "exec"), _ns)\n'
            "_test_fns = [(_n, _ns[_n]) for _n in _test_names if _n in _ns and callable(_ns[_n])]\n"
            'assert len(_test_fns) >= 2, f"Insufficient tests loaded: {len(_test_fns)}"\n'
            "_passed = 0\n"
            "_failures = []\n"
            "_orig_cwd = os.getcwd()\n"
            "for _name, _fn in _test_fns:\n"
            "    with tempfile.TemporaryDirectory() as _td:\n"
            "        os.chdir(_td)\n"
            "        try:\n"
            "            _fn()\n"
            "            _passed += 1\n"
            "        except Exception:\n"
            '            _failures.append(f"--- FAIL: {_name} ---\\n" + traceback.format_exc())\n'
            "        finally:\n"
            "            os.chdir(_orig_cwd)\n"
            '            if "matplotlib.pyplot" in sys.modules:\n'
            "                try:\n"
            '                    sys.modules["matplotlib.pyplot"].close("all")\n'
            "                except Exception:\n"
            "                    pass\n"
            "if _failures:\n"
            '    _summary = f"VERIFICATION_SUMMARY: passed={_passed} total={len(_test_fns)}"\n'
            '    raise AssertionError(_summary + "\\n" + "\\n".join(_failures))\n'
        )
        return run_python_sandbox(runner, timeout_sec=self.SANDBOX_TIMEOUT_SEC)

    @staticmethod
    def _score_result(
        load_ok: bool, verify_ok: bool, err: str, total_tests: int
    ) -> tuple[int, int, int, int]:
        if verify_ok:
            return (1, 1, total_tests, 1)
        passed = 0
        m = re.search(r"VERIFICATION_SUMMARY:\s*passed=(\d+)\s+total=(\d+)", err or "")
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