from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
import time


class VerifyAndRepairHarness(AgenticHarness):
    """
    A harness that generates a solution with self-tests, verifies it in a sandbox,
    and performs an error-guided repair if any assertions or execution steps fail.
    """

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="VerifyAndRepairHarness",
        )

        # Step 1: Generate initial solution + 3 concise self-tests
        libs_list = ", ".join(row.libs) if row.libs else "standard libraries"
        prompt = (
            f"Task: {row.instruction_prompt}\n\n"
            f"Environment: Python with {libs_list} available.\n"
            "Instructions:\n"
            "1. Write a complete, self-contained Python solution including all necessary imports.\n"
            "2. At the end of your code, include exactly 3 concise assert statements to verify "
            "correctness for standard and edge cases.\n"
            "3. Return the code in a single ```python ... ``` block."
        )

        raw_output = client.generate(prompt, usage=trace.usage)
        code = extract_python_code(raw_output)
        trace.turns_used = 1

        # Step 2: Execute code in the sandbox to verify tests
        success, logs = run_python_sandbox(code, timeout_sec=10)

        # Step 3: If failure occurs, use logs for error-guided repair
        if not success:
            repair_prompt = (
                f"The following Python code failed tests or execution:\n\n```python\n{code}\n```\n\n"
                f"Error details:\n{logs}\n\n"
                "Identify the cause of the failure (e.g., logic error, incorrect exception message, "
                "or missing import), fix the code, and provide the updated complete solution "
                "with the 3 assert statements in a single ```python block."
            )
            repair_output = client.generate(repair_prompt, usage=trace.usage)
            code = extract_python_code(repair_output)
            trace.turns_used += 1

        # Record final results
        trace.final_solution = code
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
