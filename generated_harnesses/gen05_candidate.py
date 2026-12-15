from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
import time


class SpecVerifiedHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="SpecVerifiedHarness")
        turns = 0

        libs_hint = f"Required / available libraries: {', '.join(row.libs)}\n" if row.libs else ""
        analysis_prompt = (
            "Analyze the following coding task before implementation.\n"
            f"{libs_hint}"
            f"Task:\n{row.instruction_prompt}\n\n"
            "List concisely:\n"
            "1. All necessary module imports.\n"
            "2. Exact function/class name, parameter types, and expected return type/format.\n"
            "3. Precise requirements (exact return values, messages on failure/exceptions, files/plots created).\n"
            "4. Edge cases (empty inputs, missing files/keys, invalid values) and how to handle them."
        )
        analysis = client.generate(analysis_prompt, usage=trace.usage)
        turns += 1

        code_prompt = (
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Analysis & Edge Cases:\n{analysis}\n\n"
            "Write a complete, self-contained Python solution (with all imports) adhering to the specification above.\n"
            "Ensure exact function names, return types, error messages, and edge cases are handled precisely.\n"
            "Return ONLY one ```python ... ``` block."
        )
        raw_code = client.generate(code_prompt, usage=trace.usage)
        turns += 1
        code = extract_python_code(raw_code) or raw_code.strip()

        success, output = run_python_sandbox(code, timeout_sec=8)

        while not success and turns < 4:
            turns += 1
            repair_prompt = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"The following Python code failed execution:\n"
                f"```python\n{code}\n```\n\n"
                f"Execution error:\n{output}\n\n"
                "Fix the errors while preserving all required functionality and imports.\n"
                "Return ONLY the complete corrected Python code in one ```python ... ``` block."
            )
            raw_repair = client.generate(repair_prompt, usage=trace.usage)
            repaired_code = extract_python_code(raw_repair) or raw_repair.strip()
            if repaired_code:
                code = repaired_code
            success, output = run_python_sandbox(code, timeout_sec=8)

        trace.final_solution = code
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace