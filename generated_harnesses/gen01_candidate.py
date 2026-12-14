import time
from harness_interface import AgenticHarness
from gemma_client import GemmaClient
from data_classes import TaskTrace, DataSetRow
from utils import extract_python_code, run_python_sandbox


class SelfTestRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="SelfTestRepairHarness")
        turns = 0

        # Step 1: Generate initial solution
        sol_prompt = (
            "Write a complete, self-contained Python solution (with all imports) defining `task_func` for the task below.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        sol_raw = client.generate(sol_prompt, usage=trace.usage)
        turns += 1
        solution = extract_python_code(sol_raw)

        # Step 2: Generate 3 concise self-tests
        test_prompt = (
            "Based on the following task specification, write exactly 3 concise self-tests/assertions to verify `task_func`.\n"
            "Do NOT redefine `task_func`. Return ONLY the test assertions inside one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        test_raw = client.generate(test_prompt, usage=trace.usage)
        turns += 1
        tests = extract_python_code(test_raw)

        # Step 3: Run solution with self-tests in sandbox
        test_script = f"{solution}\n\n{tests}"
        ok, output = run_python_sandbox(test_script, timeout_sec=10)

        # Step 4: Perform 1 error-guided repair if execution fails
        if not ok:
            repair_prompt = (
                "The following Python solution for `task_func` failed self-tests or raised an error during execution:\n\n"
                f"```python\n{solution}\n```\n\n"
                f"Execution Output / Traceback:\n{output}\n\n"
                f"Original Task Specification:\n{row.instruction_prompt}\n\n"
                "Fix the bug(s) and provide the complete, corrected Python solution with all imports.\n"
                "Return ONLY one ```python ... ``` block.\n"
            )
            repair_raw = client.generate(repair_prompt, usage=trace.usage)
            turns += 1
            repaired_solution = extract_python_code(repair_raw)
            if repaired_solution.strip():
                solution = repaired_solution

        trace.final_solution = solution
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace