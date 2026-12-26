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

        sol_prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Ensure the solution strictly follows the specification and handles edge cases.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        raw_sol = client.generate(sol_prompt, usage=trace.usage)
        sol_code = extract_python_code(raw_sol)

        test_prompt = (
            f"Task description:\n{row.instruction_prompt}\n\n"
            "Write exactly 3 concise self-tests using `assert` for `task_func` to verify correctness, "
            "return types, and edge cases.\n"
            "Assume `task_func` is already defined in scope. Do not redefine or re-import `task_func`.\n"
            "Return ONLY one ```python ... ``` block containing the test code."
        )
        raw_tests = client.generate(test_prompt, usage=trace.usage)
        test_code = extract_python_code(raw_tests)

        test_runner = f"{sol_code}\n\n{test_code}" if test_code.strip() else sol_code
        passed, output = run_python_sandbox(test_runner, timeout_sec=10)

        if not passed:
            test_section = (
                f"Tests executed:\n```python\n{test_code}\n```\n\n"
                if test_code.strip()
                else ""
            )
            repair_prompt = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"The following Python solution failed self-tests:\n```python\n{sol_code}\n```\n\n"
                f"{test_section}"
                f"Execution Output / Traceback:\n{output[-2000:]}\n\n"
                "Analyze the error, fix the bug, and provide the complete, self-contained Python solution (with all imports).\n"
                "Return ONLY one ```python ... ``` block containing the repaired solution (without test code)."
            )
            raw_repair = client.generate(repair_prompt, usage=trace.usage)
            repaired_sol = extract_python_code(raw_repair)
            trace.final_solution = repaired_sol if repaired_sol.strip() else sol_code
            trace.turns_used = 3
        else:
            trace.final_solution = sol_code
            trace.turns_used = 2

        trace.latency_sec = round(time.time() - t0, 2)
        return trace
