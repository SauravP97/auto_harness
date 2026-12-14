import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class PlanVerifyRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="PlanVerifyRepairHarness",
        )
        turns = 0

        # Step 1: Pre-coding analysis of imports, exact signatures, return types, and edge cases
        libs_info = ", ".join(row.libs) if row.libs else "standard library"
        plan_prompt = (
            f"Analyze the following coding task before implementation.\n"
            f"Relevant libraries: {libs_info}\n\n"
            f"Task:\n{row.instruction_prompt}\n\n"
            "Provide a concise specification breakdown:\n"
            "1. Required imports and library-specific APIs.\n"
            "2. Exact function/class names, parameters, and return types.\n"
            "3. Key edge cases (e.g., column names, empty inputs, index alignment)."
        )
        analysis = client.generate(plan_prompt, usage=trace.usage)
        turns += 1

        # Step 2: Code generation informed by the analysis
        code_prompt = (
            f"Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            f"Follow the specifications in the analysis.\n"
            f"Include a minimal sanity check under `if __name__ == '__main__':` to verify execution.\n"
            f"Return ONLY one ```python ... ``` block.\n\n"
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Analysis:\n{analysis}\n"
        )
        raw_code = client.generate(code_prompt, usage=trace.usage)
        turns += 1
        code = extract_python_code(raw_code)

        # Step 3: Verification in sandbox with iterative repair
        while turns < 4:
            success, output = run_python_sandbox(code, timeout_sec=10)
            if success:
                break

            repair_prompt = (
                f"The following Python solution encountered an error during sandbox execution:\n\n"
                f"```python\n{code}\n```\n\n"
                f"Sandbox error / traceback:\n{output}\n\n"
                f"Task:\n{row.instruction_prompt}\n\n"
                "Fix all bugs, ensuring correct column access, imports, and return types.\n"
                "Return ONLY one corrected ```python ... ``` block."
            )
            raw_code = client.generate(repair_prompt, usage=trace.usage)
            turns += 1
            code = extract_python_code(raw_code)

        trace.final_solution = code
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace