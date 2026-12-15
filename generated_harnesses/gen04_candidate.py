import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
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
        turns = 0

        # Step 1: Generate initial solution
        sol_prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        sol_raw = client.generate(sol_prompt, usage=trace.usage)
        solution = extract_python_code(sol_raw)
        turns += 1

        # Step 2: Generate 3 concise self-tests for task_func
        test_prompt = (
            f"Task description:\n{row.instruction_prompt}\n\n"
            "Write 3 concise self-tests using `assert` to verify `task_func`.\n"
            "Include any required setup or imports. Do not re-define `task_func`.\n"
            "Return ONLY executable Python test code in one ```python ... ``` block."
        )
        test_raw = client.generate(test_prompt, usage=trace.usage)
        tests = extract_python_code(test_raw)
        turns += 1

        # Step 3: Run solution with self-tests in sandbox
        combined_code = f"{solution}\n\n{tests}"
        success, output = run_python_sandbox(combined_code, timeout_sec=10)

        # Step 4: One error-guided repair if self-tests fail
        if not success:
            repair_prompt = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Candidate Solution:\n```python\n{solution}\n```\n\n"
                f"Self-Tests:\n```python\n{tests}\n```\n\n"
                f"Execution Output / Traceback:\n{output}\n\n"
                "Fix the solution so that it meets the requirements and passes the tests.\n"
                "Return ONLY the complete updated Python solution in one ```python ... ``` block."
            )
            repair_raw = client.generate(repair_prompt, usage=trace.usage)
            repaired_solution = extract_python_code(repair_raw)
            turns += 1

            rep_success, _ = run_python_sandbox(
                f"{repaired_solution}\n\n{tests}", timeout_sec=10
            )
            trace.final_solution = (
                repaired_solution if (rep_success or repaired_solution) else solution
            )
        else:
            trace.final_solution = solution

        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace