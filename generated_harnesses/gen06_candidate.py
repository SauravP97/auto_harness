import time
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class DualCandidateRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="DualCandidateRepairHarness",
        )

        libs_hint = f"\nRelevant libraries: {', '.join(row.libs)}" if row.libs else ""

        prompt_c1 = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Implement `task_func` adhering strictly to specifications, expected return types, and shapes.\n"
            f"{libs_hint}\n"
            "Return ONLY one ```python ... ``` block containing the code.\n\n"
            f"{row.instruction_prompt}\n"
        )
        cand1 = extract_python_code(client.generate(prompt_c1, usage=trace.usage))
        turns = 1

        prompt_c2 = (
            "Write an alternative, robust Python solution for the task below.\n"
            "Handle edge cases, input validation, and exact output format carefully.\n"
            f"{libs_hint}\n"
            "Implement `task_func` with all necessary imports.\n"
            "Return ONLY one ```python ... ``` block containing the code.\n\n"
            f"{row.instruction_prompt}\n"
        )
        cand2 = extract_python_code(client.generate(prompt_c2, usage=trace.usage))
        turns += 1

        prompt_tests = (
            f"Task:\n{row.instruction_prompt}\n\n"
            "Write 3-4 concise assert-based tests for `task_func` covering standard inputs and edge cases.\n"
            "Do not redefine `task_func`. Return ONLY one ```python ... ``` block with test assertions."
        )
        tests = extract_python_code(client.generate(prompt_tests, usage=trace.usage))
        turns += 1

        s1, out1 = run_python_sandbox(f"{cand1}\n\n{tests}", timeout_sec=8)
        s2, out2 = run_python_sandbox(f"{cand2}\n\n{tests}", timeout_sec=8)

        if s1:
            final_code = cand1
        elif s2:
            final_code = cand2
        else:
            c1_ok, _ = run_python_sandbox(cand1, timeout_sec=5)
            c2_ok, _ = run_python_sandbox(cand2, timeout_sec=5)

            if not c1_ok and c2_ok:
                best_cand, best_err = cand2, out2
            else:
                best_cand, best_err = cand1, out1

            prompt_repair = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Current Implementation:\n```python\n{best_cand}\n```\n\n"
                f"Self-tests:\n```python\n{tests}\n```\n\n"
                f"Execution failed with:\n{best_err}\n\n"
                "Fix all issues and provide the complete, corrected solution.\n"
                "Return ONLY one ```python ... ``` block containing the code."
            )
            repaired = extract_python_code(client.generate(prompt_repair, usage=trace.usage))
            turns += 1

            if repaired.strip():
                rep_s, _ = run_python_sandbox(repaired, timeout_sec=5)
                final_code = repaired if rep_s or not run_python_sandbox(best_cand, timeout_sec=5)[0] else best_cand
            else:
                final_code = best_cand

        trace.final_solution = final_code
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace