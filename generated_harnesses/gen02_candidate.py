import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class SpecVerifiedHarness(AgenticHarness):
    def _verify(self, code: str) -> tuple[bool, str]:
        if not code.strip():
            return False, "Generated code is empty."

        ok, out = run_python_sandbox(code, timeout_sec=10)
        if not ok:
            return False, out

        test_script = (
            "try:\n"
            "    import matplotlib\n"
            "    matplotlib.use('Agg')\n"
            "except Exception:\n"
            "    pass\n\n"
            f"{code}\n\n"
            "if __name__ == '__main__':\n"
            "    import doctest\n"
            "    doctest.testmod(verbose=False, raise_on_error=True)\n"
        )
        ok_test, out_test = run_python_sandbox(test_script, timeout_sec=10)
        if not ok_test:
            ignored_patterns = ["URLError", "ConnectionError", "getaddrinfo failed", "No route to host"]
            if not any(pattern in out_test for pattern in ignored_patterns):
                return False, out_test

        return True, ""

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="SpecVerifiedHarness")
        turns = 0

        libs_str = ", ".join(row.libs) if row.libs else "Standard library"
        precode_prompt = (
            f"Task Description:\n{row.instruction_prompt}\n\n"
            f"Target Libraries: {libs_str}\n\n"
            "Perform a pre-coding analysis before writing code:\n"
            "1. Required Imports: List all necessary imports and module requirements.\n"
            "2. Input Types & Handling: Check all parameter types (e.g. str path vs DataFrame/dict, None, empty).\n"
            "3. Edge Cases & Pitfalls: Missing keys, format variations, boundary conditions.\n"
            "4. Exact Return Type: Specify the expected return type and structure precisely.\n"
            "Keep the analysis concise and actionable."
        )
        analysis = client.generate(precode_prompt, usage=trace.usage)
        turns += 1

        code_prompt = (
            f"Task Description:\n{row.instruction_prompt}\n\n"
            f"Pre-coding Analysis:\n{analysis}\n\n"
            "Write a complete, self-contained Python solution based on the analysis above.\n"
            "- Include all required imports.\n"
            "- Handle alternative input types, edge cases, and exceptions appropriately.\n"
            "- Return the exact expected type and format.\n"
            "Return ONLY the executable code inside a single ```python ... ``` block."
        )
        code_raw = client.generate(code_prompt, usage=trace.usage)
        turns += 1
        code = extract_python_code(code_raw) or code_raw.strip()

        while turns < 4:
            ok, err = self._verify(code)
            if ok:
                break

            truncated_err = err[-1500:] if len(err) > 1500 else err
            repair_prompt = (
                f"Task Description:\n{row.instruction_prompt}\n\n"
                f"The current implementation failed verification:\n```python\n{code}\n```\n\n"
                f"Sandbox Error Traceback:\n{truncated_err}\n\n"
                "Fix the bug and ensure all imports, edge cases, and return types are correct.\n"
                "Return ONLY the updated executable code inside a single ```python ... ``` block."
            )
            code_raw = client.generate(repair_prompt, usage=trace.usage)
            turns += 1
            code = extract_python_code(code_raw) or code_raw.strip()

        trace.final_solution = code
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace