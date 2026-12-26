import time

from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
from auto_harness_with_tools import introspect_libs, parse_libs_field

_SANDBOX_PRELUDE = (
    "import os, tempfile, atexit\n"
    "os.environ['MPLBACKEND'] = 'Agg'\n"
    "_sandbox_tmp = tempfile.TemporaryDirectory()\n"
    "os.chdir(_sandbox_tmp.name)\n"
    "atexit.register(_sandbox_tmp.cleanup)\n"
)


class IntrospectTestRepairHarness(AgenticHarness):
    """Introspects installed library APIs, generates solution + targeted self-tests, and runs 1 repair turn on failure."""

    def _run_sandbox(
        self, solution: str, tests: str = "", timeout_sec: int = 10
    ) -> tuple[bool, str]:
        script = f"{_SANDBOX_PRELUDE}\n{solution}\n"
        if tests:
            script += f"\n# --- SELF-TESTS ---\n{tests}\n"
        return run_python_sandbox(script, timeout_sec=timeout_sec)

    @staticmethod
    def _tail(text: str, limit: int = 1500) -> str:
        text = (text or "").strip()
        return text[-limit:] if len(text) > limit else text

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name=self.__class__.__name__,
        )

        libs = parse_libs_field(row.libs)
        api_docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()[
            :3500
        ]
        api_section = (
            f"\nInstalled library API reference (use these exact signatures & return types):\n{api_docs}\n"
            if api_docs
            else ""
        )

        # Turn 1: API-grounded solution generation
        sol_prompt = (
            "Write a complete, self-contained Python solution for the task below.\n"
            "Requirements:\n"
            "- Keep the exact starter imports, constants, function name, and default parameter values.\n"
            "- Match installed library signatures and return-value ordering exactly.\n"
            "- Validate inputs explicitly; never wrap core logic in a broad `except Exception` that masks API bugs.\n"
            "- Verify exact return types, column names, plot Axes objects, and edge cases (empty/single/invalid inputs).\n"
            "- Keep code concise (no verbose docstrings). Return ONLY one ```python ... ``` block.\n"
            f"Libraries: {', '.join(libs) if libs else 'standard library'}\n"
            f"{api_section}\n"
            f"Task:\n{row.instruction_prompt}\n"
        )
        raw_sol = client.generate(sol_prompt, usage=trace.usage, max_output_tokens=2048)
        solution = extract_python_code(raw_sol) or raw_sol.strip()
        turns = 1

        # Turn 2: Targeted self-test generation & sandbox verification
        test_prompt = (
            "Write a concise, fast Python self-test script (20-45 lines) to verify the solution below.\n"
            "Rules:\n"
            "- Assume the solution and its imports are already defined above; do NOT redefine or import `task_func`.\n"
            "- Test typical/default calls and assert exact return types, tuple lengths, DataFrame columns, or Axes objects.\n"
            "- Test required exception cases with try/except, and verify valid inputs do NOT raise unexpected errors.\n"
            "- Test edge cases (empty/single inputs, round-trip file/decryption checks if files are created).\n"
            "- Avoid slow sleeps or live network calls (mock URLs or use local data if needed) and never call plt.show().\n"
            "- Return ONLY one ```python ... ``` block.\n\n"
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Solution:\n```python\n{solution}\n```\n"
        )
        raw_tests = client.generate(
            test_prompt, usage=trace.usage, max_output_tokens=1024
        )
        tests = extract_python_code(raw_tests)
        turns = 2

        ok, output = self._run_sandbox(solution, tests, timeout_sec=10)

        # Turn 3: Compact traceback repair turn if sandbox failed
        if not ok:
            trace.errors.append(f"turn2_fail: {self._tail(output, 600)}")
            compact_api = (
                f"\nInstalled API reference:\n{api_docs[:2000]}\n" if api_docs else ""
            )
            repair_prompt = (
                "The solution failed sandbox self-tests. Diagnose the traceback and fix all bugs in the solution\n"
                "(e.g., API signature/version mismatches, wrong return order/type, missing edge cases, or overbroad except blocks).\n"
                "If the failure came from a flaw in the self-test rather than the solution, still double-check the solution "
                "against the task specification and installed APIs.\n"
                "Return ONLY the complete, fixed solution in ONE ```python ... ``` block.\n"
                f"{compact_api}\n"
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Current solution:\n```python\n{solution}\n```\n\n"
                f"Self-test script:\n```python\n{tests}\n```\n\n"
                f"Sandbox traceback:\n{self._tail(output, 1500)}\n"
            )
            raw_repair = client.generate(
                repair_prompt, usage=trace.usage, max_output_tokens=2048
            )
            repaired = extract_python_code(raw_repair) or raw_repair.strip()
            turns = 3

            if repaired:
                ok2, out2 = self._run_sandbox(repaired, tests, timeout_sec=10)
                if ok2:
                    solution = repaired
                else:
                    trace.errors.append(f"turn3_retest_fail: {self._tail(out2, 600)}")
                    loads_ok, _ = self._run_sandbox(repaired, "", timeout_sec=5)
                    if loads_ok:
                        solution = repaired

        trace.final_solution = solution
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
