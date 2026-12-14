import time
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class PreCodeVerifyHarness(AgenticHarness):
    def _strip_main(self, code: str) -> str:
        lines = []
        for line in code.splitlines():
            if line.strip().startswith(
                ("if __name__ == '__main__':", 'if __name__ == "__main__":')
            ):
                break
            lines.append(line)
        cleaned = "\n".join(lines).strip()
        return cleaned if "def " in cleaned else code

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="PreCodeVerifyHarness",
        )

        libs_info = (
            f"Relevant libraries: {', '.join(row.libs)}" if row.libs else ""
        )
        plan_prompt = (
            "Analyze the coding task below before writing code:\n\n"
            f"Task:\n{row.instruction_prompt}\n\n"
            f"{libs_info}\n\n"
            "Carefully specify:\n"
            "1. Required imports (standard library and external packages).\n"
            "2. Exact function name, parameter types, and return type/data structure.\n"
            "3. Edge cases, potential pitfalls, and execution constraints.\n"
            "Provide a concise specification."
        )
        spec = client.generate(plan_prompt, usage=trace.usage)
        trace.turns_used = 1

        code_prompt = (
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Specification & Analysis:\n{spec}\n\n"
            "Write a complete, self-contained Python solution (with all imports).\n"
            "Ensure the function signature and exact return format match the requirements.\n"
            "Under `if __name__ == '__main__':`, include a minimal smoke check verifying basic execution without blocking (avoid plt.show() or heavy loops).\n"
            "Return ONLY one ```python ... ``` block."
        )
        raw_code = client.generate(code_prompt, usage=trace.usage)
        trace.turns_used += 1
        code = extract_python_code(raw_code)

        for _ in range(2):
            if trace.turns_used >= 4:
                break

            success, output = run_python_sandbox(code, timeout_sec=8)
            if success:
                break

            repair_prompt = (
                f"The following Python code failed execution in sandbox:\n\n"
                f"```python\n{code}\n```\n\n"
                f"Error output:\n{output}\n\n"
                f"Task:\n{row.instruction_prompt}\n\n"
                "Fix all issues and provide the complete, corrected Python solution.\n"
                "Return ONLY one ```python ... ``` block."
            )
            repaired_raw = client.generate(repair_prompt, usage=trace.usage)
            trace.turns_used += 1
            repaired_code = extract_python_code(repaired_raw)
            if repaired_code.strip():
                code = repaired_code

        trace.final_solution = self._strip_main(code)
        trace.latency_sec = round(time.time() - t0, 2)
        return trace