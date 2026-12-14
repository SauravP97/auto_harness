import time
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class SelfTestRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="SelfTestRepairHarness")

        # Step 1: Generate initial implementation
        sol_prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Follow the function signature and instructions precisely.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        raw_sol = client.generate(sol_prompt, usage=trace.usage)
        sol = extract_python_code(raw_sol)
        turns = 1

        # Step 2: Generate 3 concise self-tests for task_func
        test_prompt = (
            f"Task:\n{row.instruction_prompt}\n\n"
            "Write exactly 3 concise self-tests using `assert` to verify `task_func`. "
            "Focus on sanity checks: calling `task_func` with representative inputs and checking return types/shapes. "
            "Avoid overly rigid assertions that may flake. Do not redefine `task_func`. "
            "Return ONLY one ```python ... ``` block containing the test code."
        )
        raw_tests = client.generate(test_prompt, usage=trace.usage)
        tests = extract_python_code(raw_tests)
        turns += 1

        # Step 3: Run solution with self-tests in sandbox
        script = f"{sol}\n\n{tests}" if tests.strip() else sol
        success, output = run_python_sandbox(script, timeout_sec=10)

        # Step 4: 1 error-guided repair if execution fails
        if not success:
            repair_prompt = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Current Solution:\n```python\n{sol}\n```\n\n"
                f"Execution failed with the following error:\n{output}\n\n"
                "Fix the solution to resolve the error. Ensure all required imports are included and logic is correct. "
                "Return ONLY one ```python ... ``` block with the fixed solution."
            )
            raw_repair = client.generate(repair_prompt, usage=trace.usage)
            repaired_sol = extract_python_code(raw_repair)
            turns += 1
            if repaired_sol.strip():
                sol = repaired_sol

        trace.final_solution = sol
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace