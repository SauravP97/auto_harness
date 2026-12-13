from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
import time


class ValidationHarness(AgenticHarness):
    """
    An agentic harness that generates two candidate solutions with self-tests,
    validates them in a sandbox, and performs a repair step if both fail.
    """

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id, model=client.model, harness_name="ValidationHarness"
        )

        # Step 1: Generate 2 candidate solutions with internal unit tests
        candidates = []
        for i in range(2):
            prompt = (
                f"Task: {row.instruction_prompt}\n"
                f"Required Libraries: {row.libs}\n\n"
                "Write a complete, self-contained Python solution (with all imports). "
                "Include 3-5 unit tests using `assert` inside a `if __name__ == '__main__':` block. "
                "Ensure error messages and exception handling are exact. "
                f"Variant Attempt {i+1}:"
            )
            raw = client.generate(prompt, usage=trace.usage)
            candidates.append(extract_python_code(raw))

        trace.turns_used = 2
        best_solution = candidates[0]
        logs = []
        passed_any = False

        # Step 2: Validate candidates in the sandbox
        for code in candidates:
            success, output = run_python_sandbox(code)
            logs.append(output)
            if success:
                best_solution = code
                passed_any = True
                break

        # Step 3: If both failed self-tests, attempt a repair on the first candidate
        if not passed_any:
            repair_prompt = (
                f"Instruction: {row.instruction_prompt}\n"
                f"The following code failed its self-tests:\n\n```python\n{candidates[0]}\n```\n\n"
                f"Error Log:\n{logs[0]}\n\n"
                "Fix the code. Pay extremely close attention to the exact string format of error messages "
                "and ensure all edge cases mentioned in the instruction are handled. Return ONLY the code."
            )
            repair_raw = client.generate(repair_prompt, usage=trace.usage)
            best_solution = extract_python_code(repair_raw)
            trace.turns_used += 1

        trace.final_solution = best_solution
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
