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

        # Turn 1: Standard candidate solution
        prompt_sol1 = (
            "Write a complete, self-contained Python solution (with all necessary imports) for the task below.\n"
            "Implement the required `task_func` following all instructions and return types.\n"
            f"{libs_hint}\n"
            "Return ONLY one ```python ... ``` block containing the code.\n\n"
            f"{row.instruction_prompt}\n"
        )
        sol1 = extract_python_code(client.generate(prompt_sol1, usage=trace.usage))
        turns = 1

        # Turn 2: Alternative candidate focusing strictly on edge cases and specs
        prompt_sol2 = (
            "Write an alternative, robust Python solution (with all necessary imports) for the task below.\n"
            "Pay close attention to edge cases, empty collections, exact return structures, and exception types.\n"
            f"{libs_hint}\n"
            "Return ONLY one ```python ... ``` block containing the code.\n\n"
            f"{row.instruction_prompt}\n"
        )
        sol2 = extract_python_code(client.generate(prompt_sol2, usage=trace.usage))
        turns += 1

        # Turn 3: Generate self-test assertions
        prompt_tests = (
            f"Task:\n{row.instruction_prompt}\n\n"
            "Write 3-4 concise self-tests for `task_func` using assert statements.\n"
            "Cover typical behavior, return types/shapes, and edge cases specified in the task description.\n"
            "Return ONLY one ```python ... ``` block containing the test assertions."
        )
        test_code = extract_python_code(client.generate(prompt_tests, usage=trace.usage))
        turns += 1

        # Evaluate both candidates against the assertions
        ok1, out1 = run_python_sandbox(f"{sol1}\n\n{test_code}", timeout_sec=10)
        ok2, out2 = run_python_sandbox(f"{sol2}\n\n{test_code}", timeout_sec=10)

        if ok1:
            best_sol = sol1
        elif ok2:
            best_sol = sol2
        else:
            # Score candidate quality: favor execution that reached assertions over syntax/import failures
            score1 = (0 if "SyntaxError" in out1 else 1) + (1 if "AssertionError" in out1 else 0)
            score2 = (0 if "SyntaxError" in out2 else 1) + (1 if "AssertionError" in out2 else 0)
            target_sol, target_out = (sol2, out2) if score2 > score1 else (sol1, out1)

            # Turn 4: Error-guided repair of the stronger candidate
            prompt_repair = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Current Solution:\n```python\n{target_sol}\n```\n\n"
                f"Self-tests:\n```python\n{test_code}\n```\n\n"
                f"Running the solution produced this error:\n{target_out}\n\n"
                "Fix the bug. Return ONLY one ```python ... ``` block containing the complete, "
                "corrected Python solution (do not include the test code)."
            )
            repaired = extract_python_code(client.generate(prompt_repair, usage=trace.usage))
            turns += 1

            if repaired.strip():
                r_ok, _ = run_python_sandbox(repaired, timeout_sec=5)
                best_sol = repaired if r_ok or not target_sol.strip() else target_sol
            else:
                best_sol = target_sol or sol1

        trace.final_solution = best_sol
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace