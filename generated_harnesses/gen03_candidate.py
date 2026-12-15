import time
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class SelfRefiningHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="SelfRefiningHarness")

        p1 = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Ensure all edge cases, input validation, and expected return types/formats are strictly handled.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        c1 = extract_python_code(client.generate(p1, usage=trace.usage))
        turns = 1

        p2 = (
            "Analyze the task below carefully, considering edge cases, exceptions, and exact return values.\n"
            "Write a complete, self-contained, and robust Python solution (with all imports).\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        c2 = extract_python_code(client.generate(p2, usage=trace.usage))
        turns += 1

        ptest = (
            "Write a set of concise Python assert statements to test a solution for the task below.\n"
            "Assume the required solution function and all necessary imports are already in namespace.\n"
            "Test both typical inputs and key edge cases.\n"
            "Do NOT implement the solution function. Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        tests = extract_python_code(client.generate(ptest, usage=trace.usage))
        turns += 1

        def eval_candidate(cand: str) -> tuple[int, str]:
            if not cand.strip():
                return 0, "Empty solution"
            ok_base, out_base = run_python_sandbox(cand)
            if not ok_base:
                return 0, out_base
            ok_test, out_test = run_python_sandbox(f"{cand}\n\n{tests}")
            if ok_test:
                return 3, out_test
            if "AssertionError" in out_test:
                return 2, out_test
            return 1, out_test

        score1, err1 = eval_candidate(c1)
        score2, err2 = eval_candidate(c2)

        if score2 > score1:
            best_cand, best_score, best_err = c2, score2, err2
        else:
            best_cand, best_score, best_err = c1, score1, err1

        if best_score < 3:
            p_repair = (
                "The following Python solution failed during test execution.\n\n"
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Solution:\n{best_cand}\n\n"
                f"Execution Error / Test Traceback:\n{best_err}\n\n"
                "Fix the bugs and provide a complete, self-contained Python solution (with all imports).\n"
                "Return ONLY one ```python ... ``` block.\n"
            )
            repaired = extract_python_code(client.generate(p_repair, usage=trace.usage))
            turns += 1

            rep_score, _ = eval_candidate(repaired)
            if rep_score >= best_score and repaired.strip():
                best_cand = repaired

        trace.final_solution = best_cand
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace