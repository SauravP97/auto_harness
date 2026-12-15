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

        p1 = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Ensure the solution strictly follows specifications and handles edge cases.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        sol1 = extract_python_code(client.generate(p1, usage=trace.usage))

        p2 = (
            "Write an alternative, robust Python solution (with all imports) for the task below.\n"
            "Focus on clean code, exact return types, correct error handling, and corner cases.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        sol2 = extract_python_code(client.generate(p2, usage=trace.usage))

        test_prompt = (
            f"Task description:\n{row.instruction_prompt}\n\n"
            "Write 3-4 concise unit tests using `assert` for `task_func` to verify correctness, "
            "return types, and edge cases.\n"
            "Assume `task_func` is already defined in scope. Do not redefine or re-import `task_func`.\n"
            "Return ONLY one ```python ... ``` block containing the test assertions."
        )
        test_code = extract_python_code(client.generate(test_prompt, usage=trace.usage))

        runner1 = f"{sol1}\n\n{test_code}" if test_code.strip() else sol1
        runner2 = f"{sol2}\n\n{test_code}" if test_code.strip() else sol2

        passed1, out1 = (
            run_python_sandbox(runner1, timeout_sec=8)
            if sol1.strip()
            else (False, "Empty solution")
        )
        passed2, out2 = (
            run_python_sandbox(runner2, timeout_sec=8)
            if sol2.strip()
            else (False, "Empty solution")
        )

        if passed1:
            trace.final_solution = sol1
            trace.turns_used = 3
        elif passed2:
            trace.final_solution = sol2
            trace.turns_used = 3
        else:
            def score(sol: str, out: str) -> int:
                if not sol.strip():
                    return -100
                s = 0
                ok, _ = run_python_sandbox(sol, timeout_sec=5)
                if ok:
                    s += 10
                if "AssertionError" in out:
                    s += 5
                if "TimeoutError" in out or "timed out" in out.lower():
                    s -= 10
                return s

            best_sol, best_out = (
                (sol1, out1) if score(sol1, out1) >= score(sol2, out2) else (sol2, out2)
            )

            test_sec = (
                f"Tests executed:\n```python\n{test_code}\n```\n\n"
                if test_code.strip()
                else ""
            )
            repair_prompt = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"The following Python solution failed validation:\n```python\n{best_sol}\n```\n\n"
                f"{test_sec}"
                f"Execution Output / Traceback:\n{best_out[-2000:]}\n\n"
                "Analyze the error, fix the bug, and provide the complete, self-contained Python solution (with all imports).\n"
                "Return ONLY one ```python ... ``` block containing the repaired solution (without test code)."
            )
            repaired_sol = extract_python_code(client.generate(repair_prompt, usage=trace.usage))
            trace.final_solution = (
                repaired_sol if repaired_sol.strip() else (best_sol if best_sol.strip() else sol1)
            )
            trace.turns_used = 4

        trace.latency_sec = round(time.time() - t0, 2)
        return trace