import time
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class PreCodeVerifyHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="PreCodeVerifyHarness",
        )

        libs_str = ", ".join(row.libs) if row.libs else "standard library"
        spec_prompt = (
            "Analyze the following Python programming task before implementation.\n"
            f"Libraries: {libs_str}\n"
            f"Instruction:\n{row.instruction_prompt}\n\n"
            "Provide a concise analysis:\n"
            "1. Required imports from the specified libraries.\n"
            "2. Exact function/class signatures and return types.\n"
            "3. Exact string literals, dictionary keys, column names, or plot labels/titles.\n"
            "4. Required input validations and exceptions to raise (e.g., ValueError, TypeError).\n"
            "5. Edge cases (e.g., empty collections, missing files, invalid bounds)."
        )
        spec = client.generate(spec_prompt, usage=trace.usage)
        turns = 1

        code_prompt = (
            "Write a complete, self-contained Python solution (including all imports) "
            "implementing the task according to the specification.\n\n"
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Pre-coding Analysis:\n{spec}\n\n"
            "Rules:\n"
            "- Implement all required functions/classes precisely as specified.\n"
            "- Strictly preserve all exact strings, plot titles, column names, and return types.\n"
            "- Validate inputs and raise appropriate exceptions (e.g., ValueError) when required.\n"
            "- Handle edge cases cleanly without unintended side-effects.\n"
            "- Only define imports, constants, and functions/classes; do not run top-level test calls.\n"
            "Return ONLY one ```python ... ``` block.\n"
        )
        raw_code = client.generate(code_prompt, usage=trace.usage)
        turns += 1

        code = extract_python_code(raw_code) or raw_code

        while turns < 4:
            success, output = run_python_sandbox(code)
            if success:
                break
            repair_prompt = (
                "The following Python code failed verification with this error:\n"
                f"```\n{output[:1500]}\n```\n\n"
                f"Code:\n```python\n{code}\n```\n\n"
                f"Task:\n{row.instruction_prompt}\n\n"
                "Fix all syntax, import, or runtime issues while maintaining exact requirements.\n"
                "Return ONLY one ```python ... ``` block."
            )
            repaired_raw = client.generate(repair_prompt, usage=trace.usage)
            turns += 1
            repaired_code = extract_python_code(repaired_raw)
            if repaired_code.strip():
                code = repaired_code

        trace.final_solution = code
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace