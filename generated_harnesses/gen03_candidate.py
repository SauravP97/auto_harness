import time
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class DualCandidateVerifyHarness(AgenticHarness):
    def _strip_main(self, code: str) -> str:
        lines = []
        for line in code.splitlines():
            if line.strip().startswith(
                ("if __name__ == '__main__':", 'if __name__ == "__main__":')
            ):
                break
            lines.append(line)
        cleaned = "\n".join(lines).strip()
        return cleaned if ("def " in cleaned or "class " in cleaned) else code

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="DualCandidateVerifyHarness",
        )

        libs_info = f"Libraries: {', '.join(row.libs)}" if row.libs else ""

        # 1. Candidate A
        p1 = (
            f"Task:\n{row.instruction_prompt}\n\n{libs_info}\n\n"
            "Write a complete, self-contained Python solution.\n"
            "Ensure correct function signature, all required imports, and exact return types.\n"
            "Return ONLY the solution in a ```python ... ``` block."
        )
        cand1 = self._strip_main(extract_python_code(client.generate(p1, usage=trace.usage)))
        trace.turns_used = 1

        # 2. Candidate B (alternative approach focusing on edge cases & formatting)
        p2 = (
            f"Task:\n{row.instruction_prompt}\n\n{libs_info}\n\n"
            "Provide an alternative, robust Python solution.\n"
            "Pay close attention to edge cases, exceptions, and exact output data structures.\n"
            "Return ONLY the solution in a ```python ... ``` block."
        )
        cand2 = self._strip_main(extract_python_code(client.generate(p2, usage=trace.usage)))
        trace.turns_used += 1

        # 3. Generate edge-case test assertions
        p_tests = (
            f"Task:\n{row.instruction_prompt}\n\n"
            "Write 3-4 concise validation assertions testing the function on standard and edge cases.\n"
            "Assume the solution function is already defined in the namespace.\n"
            "Import any necessary standard/mocking modules. Do not re-define the function.\n"
            "Return ONLY executable assert statements inside a ```python ... ``` block."
        )
        tests = extract_python_code(client.generate(p_tests, usage=trace.usage))
        trace.turns_used += 1

        def evaluate(code: str) -> tuple[int, str]:
            if not code.strip():
                return 0, "Empty code"
            ok_base, out_base = run_python_sandbox(code, timeout_sec=5)
            if not ok_base:
                return 0, out_base
            if not tests.strip():
                return 3, ""
            ok_test, out_test = run_python_sandbox(f"{code}\n\n{tests}", timeout_sec=6)
            if ok_test:
                return 3, ""
            return 1, out_test

        score1, err1 = evaluate(cand1)
        score2, err2 = evaluate(cand2)

        if score1 == 3:
            chosen = cand1
        elif score2 == 3:
            chosen = cand2
        else:
            # Pick stronger candidate (prefer cand2 if it scored higher, else cand1)
            stronger, err = (cand2, err2) if score2 > score1 else (cand1, err1)
            p_repair = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Candidate Solution:\n```python\n{stronger}\n```\n\n"
                f"Validation Tests:\n```python\n{tests}\n```\n\n"
                f"Execution Output / Failure:\n{err}\n\n"
                "Fix all issues and return the complete, corrected Python solution.\n"
                "Return ONLY the code block in ```python ... ```."
            )
            repaired = self._strip_main(
                extract_python_code(client.generate(p_repair, usage=trace.usage))
            )
            trace.turns_used += 1

            ok_rep, _ = run_python_sandbox(repaired, timeout_sec=5)
            chosen = repaired if (ok_rep or not stronger.strip()) else stronger

        trace.final_solution = chosen
        trace.latency_sec = round(time.time() - t0, 2)
        return trace