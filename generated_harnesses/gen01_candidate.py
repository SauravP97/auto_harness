import time
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class SelfTestRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="SelfTestRepairHarness")
        turns = 0

        libs_info = f"\nExpected libraries: {', '.join(row.libs)}" if row.libs else ""

        # 1. Generate initial solution
        solution_prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Implement `task_func` accurately, matching the signature, return types, and specified exceptions.\n"
            f"{libs_info}\n"
            "Return ONLY the executable code inside a single ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        sol_resp = client.generate(solution_prompt, usage=trace.usage)
        solution = extract_python_code(sol_resp)
        turns += 1

        # 2. Generate 3 concise self-tests
        test_prompt = (
            "Based on the following task description, write 3 concise self-tests for `task_func`.\n"
            "Focus on typical input, edge cases, and expected return types/values.\n"
            "Use plain top-level `assert` statements (or invoke your test functions at module level) "
            "so they execute immediately when run.\n"
            "Return ONLY the test code inside a single ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        test_resp = client.generate(test_prompt, usage=trace.usage)
        tests = extract_python_code(test_resp)
        turns += 1

        # 3. Validate solution with self-tests in sandbox
        combined_code = f"{solution}\n\n{tests}" if tests.strip() else solution
        success, output = run_python_sandbox(combined_code, timeout_sec=10)

        # 4. Error-guided repair if validation fails
        if not success:
            repair_prompt = (
                "The solution failed self-testing in a sandbox environment.\n\n"
                f"Task specification:\n{row.instruction_prompt}\n\n"
                f"Current solution:\n```python\n{solution}\n```\n\n"
                f"Error traceback:\n{output[-1500:]}\n\n"
                "Fix all issues and provide the complete, working Python solution with all imports.\n"
                "Return ONLY the corrected code inside a single ```python ... ``` block.\n"
            )
            repair_resp = client.generate(repair_prompt, usage=trace.usage)
            repaired_solution = extract_python_code(repair_resp)
            turns += 1

            if repaired_solution.strip():
                solution = repaired_solution

        trace.final_solution = solution
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace