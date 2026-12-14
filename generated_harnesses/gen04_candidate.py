import time
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class SelfTestRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SelfTestRepairHarness",
        )

        libs_hint = f"\nRelevant libraries: {', '.join(row.libs)}" if row.libs else ""

        # Turn 1: Generate initial solution with strict edge-case and type guidance
        prompt_sol = (
            "Write a complete, self-contained Python solution (including all necessary imports) for the task below.\n"
            "Implement `task_func` precisely matching specifications, return types, and argument defaults.\n"
            "Handle edge cases (e.g., empty inputs, boundary values, exact column names/keys) and explicitly "
            "raise required exceptions (such as ValueError or TypeError) where specified.\n"
            f"{libs_hint}\n"
            "Return ONLY one ```python ... ``` block containing the code.\n\n"
            f"{row.instruction_prompt}\n"
        )
        raw_sol = client.generate(prompt_sol, usage=trace.usage)
        sol_code = extract_python_code(raw_sol)
        turns = 1

        # Turn 2: Generate 3 targeted self-tests
        prompt_tests = (
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Solution:\n```python\n{sol_code}\n```\n\n"
            "Write exactly 3 concise self-tests for `task_func` using assert statements:\n"
            "1. Standard case: verify expected return type and structural properties.\n"
            "2. Edge case: test empty, boundary, or minimum inputs.\n"
            "3. Exception/validation case: test that invalid inputs raise the expected exception (e.g. ValueError) if specified.\n"
            "Focus on shapes, types, and logic rather than guessing non-deterministic random or floating-point values.\n"
            "Return ONLY one ```python ... ``` block containing the test assertions."
        )
        raw_tests = client.generate(prompt_tests, usage=trace.usage)
        test_code = extract_python_code(raw_tests)
        turns += 1

        # Execute solution with self-tests in sandbox
        combined_code = f"{sol_code}\n\n{test_code}"
        success, output = run_python_sandbox(combined_code, timeout_sec=10)

        # Turn 3: Error-guided repair if execution fails
        if not success:
            err_msg = output[-2000:] if len(output) > 2000 else output
            prompt_repair = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Current Solution:\n```python\n{sol_code}\n```\n\n"
                f"Tests:\n```python\n{test_code}\n```\n\n"
                f"Running the solution with self-tests produced this error:\n{err_msg}\n\n"
                "Fix the bug in the solution to satisfy all requirements and handle edge cases correctly. "
                "Return ONLY one ```python ... ``` block containing the complete, corrected Python solution."
            )
            raw_repair = client.generate(prompt_repair, usage=trace.usage)
            repaired_code = extract_python_code(raw_repair)
            turns += 1

            if repaired_code.strip():
                rep_ok, _ = run_python_sandbox(repaired_code, timeout_sec=5)
                orig_ok, _ = run_python_sandbox(sol_code, timeout_sec=5)
                if rep_ok or not orig_ok:
                    sol_code = repaired_code

        trace.final_solution = sol_code
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace