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
        turns = 0

        # Step 1: Generate initial solution
        prompt_sol = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Define `task_func` exactly as specified.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        raw_sol = client.generate(prompt_sol, usage=trace.usage)
        turns += 1
        solution = extract_python_code(raw_sol)

        # Step 2: Generate 3 concise self-tests
        prompt_tests = (
            f"Task description:\n{row.instruction_prompt}\n\n"
            "Write 3 concise self-tests using assert statements to verify `task_func`.\n"
            "Include any minimal sample inputs and necessary imports. Do NOT redefine `task_func`.\n"
            "Return ONLY one ```python ... ``` block containing the test assertions.\n"
        )
        raw_tests = client.generate(prompt_tests, usage=trace.usage)
        turns += 1
        tests = extract_python_code(raw_tests)

        # Step 3: Run solution + tests in sandbox
        test_script = f"{solution}\n\n{tests}\n"
        success, output = run_python_sandbox(test_script, timeout_sec=10)

        # Step 4: Repair if tests failed
        if not success:
            prompt_repair = (
                f"Task description:\n{row.instruction_prompt}\n\n"
                f"Current solution:\n```python\n{solution}\n```\n\n"
                f"Tests:\n```python\n{tests}\n```\n\n"
                f"Execution error:\n{output}\n\n"
                "Fix any bugs in `task_func` to satisfy the task description and pass the tests.\n"
                "If a test contradicted the task specification, prioritize the task specification.\n"
                "Return ONLY one ```python ... ``` block with the complete, self-contained corrected solution."
            )
            raw_repaired = client.generate(prompt_repair, usage=trace.usage)
            turns += 1
            repaired_solution = extract_python_code(raw_repaired)
            if repaired_solution.strip():
                solution = repaired_solution

        trace.final_solution = solution
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace