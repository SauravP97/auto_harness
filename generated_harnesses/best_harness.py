import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class SelfTestRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="SelfTestRepairHarness")
        turns = 0

        # Step 1: Generate initial solution
        prompt_sol = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        raw_sol = client.generate(prompt_sol, usage=trace.usage)
        solution = extract_python_code(raw_sol)
        turns += 1

        # Step 2: Generate 3 concise self-tests
        prompt_tests = (
            f"Task description:\n{row.instruction_prompt}\n\n"
            f"Candidate solution:\n```python\n{solution}\n```\n\n"
            "Generate 3 concise assert-based self-tests for `task_func` (or the main function).\n"
            "Use only valid inputs and avoid non-standard or read-only file paths.\n"
            "Return ONLY one ```python ... ``` block containing the tests."
        )
        raw_tests = client.generate(prompt_tests, usage=trace.usage)
        tests = extract_python_code(raw_tests)
        turns += 1

        # Step 3: Run solution and tests in sandbox
        test_script = f"{solution}\n\n{tests}"
        success, output = run_python_sandbox(test_script, timeout_sec=10)

        # Step 4: 1 error-guided repair if failed
        if not success:
            prompt_repair = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Candidate code and tests:\n```python\n{test_script}\n```\n\n"
                f"Execution failed with error:\n{output}\n\n"
                "Fix the solution. Ensure proper syntax, all required imports, and correct logic.\n"
                "Return ONLY one ```python ... ``` block containing the complete fixed solution."
            )
            raw_repair = client.generate(prompt_repair, usage=trace.usage)
            repaired_solution = extract_python_code(raw_repair)
            turns += 1

            if repaired_solution.strip():
                rep_success, _ = run_python_sandbox(f"{repaired_solution}\n\n{tests}", timeout_sec=10)
                orig_self_success, _ = run_python_sandbox(solution, timeout_sec=10)
                if rep_success or not orig_self_success:
                    solution = repaired_solution

        trace.final_solution = solution
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace