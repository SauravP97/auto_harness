import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class VerifiedAgenticHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="VerifiedAgenticHarness")
        turns = 0

        # Step 1: Pre-coding checklist for imports, signatures, return types, and edge cases
        libs_hint = ", ".join(row.libs) if row.libs else "None specified"
        plan_prompt = (
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Libraries to consider: {libs_hint}\n\n"
            "Analyze the task requirements before coding:\n"
            "1. Exact function or class name and parameter signatures.\n"
            "2. All required imports (standard library and external).\n"
            "3. Exact return type, structure, and expected values/messages.\n"
            "4. Edge cases, potential pitfalls (e.g., file handling, timeouts, exact error strings).\n"
            "Provide a concise analysis."
        )
        plan = client.generate(plan_prompt, usage=trace.usage)
        turns += 1

        # Step 2: Implementation guided by pre-coding checklist
        code_prompt = (
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Pre-Coding Specifications & Checklist:\n{plan}\n\n"
            "Write a complete, self-contained Python solution (with all necessary imports) adhering to the specifications above.\n"
            "Return ONLY the executable code inside a single ```python ... ``` block."
        )
        raw_code = client.generate(code_prompt, usage=trace.usage)
        turns += 1
        code = extract_python_code(raw_code) or raw_code

        # Step 3: Sandbox verification & iterative repair (up to 2 repair turns, max 4 calls total)
        while turns < 4:
            success, output = run_python_sandbox(code, timeout_sec=10)
            if success:
                break

            repair_prompt = (
                f"The following Python code failed when executed in the sandbox:\n\n"
                f"```python\n{code}\n```\n\n"
                f"Execution Output / Error:\n{output}\n\n"
                f"Original Task:\n{row.instruction_prompt}\n\n"
                "Fix the error completely. Ensure all necessary imports are present and syntax is valid.\n"
                "Return ONLY the complete corrected Python code inside a single ```python ... ``` block."
            )
            raw_code = client.generate(repair_prompt, usage=trace.usage)
            turns += 1
            code = extract_python_code(raw_code) or raw_code

        trace.final_solution = code
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace