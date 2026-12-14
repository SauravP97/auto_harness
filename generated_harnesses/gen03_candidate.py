import time
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class BestOfTwoWithVerificationHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="BestOfTwoWithVerificationHarness")
        turns = 0

        # 1. Candidate 1: Standard comprehensive solution
        cand1_prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Ensure edge cases and flexible input types (e.g. str paths vs objects) are handled properly.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        raw_c1 = client.generate(cand1_prompt, usage=trace.usage)
        cand1 = extract_python_code(raw_c1)
        turns += 1

        # 2. Candidate 2: Alternative robust implementation
        cand2_prompt = (
            "Write an alternative, highly defensive Python solution (with all imports) for the task below.\n"
            "Pay close attention to type conversions, missing inputs, and exact return schemas.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        raw_c2 = client.generate(cand2_prompt, usage=trace.usage)
        cand2 = extract_python_code(raw_c2)
        turns += 1

        # 3. Generate self-contained validation assertions
        test_prompt = (
            "Based on the following task, write 2-3 concise validation test cases using `assert`.\n"
            "Do NOT define the solution function itself. Wrap assertions in `def _run_tests():` "
            "and call `_run_tests()` at the end. Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        raw_tests = client.generate(test_prompt, usage=trace.usage)
        test_code = extract_python_code(raw_tests)
        turns += 1

        def evaluate(cand: str) -> tuple[bool, str]:
            if not cand.strip():
                return False, "Empty solution"
            return run_python_sandbox(f"{cand}\n\n{test_code}\n", timeout_sec=8)

        ok1, out1 = evaluate(cand1)
        ok2, out2 = evaluate(cand2)

        if ok1:
            trace.final_solution = cand1
        elif ok2:
            trace.final_solution = cand2
        else:
            # Score failure closeness: prefer candidates reaching assertions over syntax/import crashes
            def score_failure(out: str) -> int:
                if "AssertionError" in out:
                    return 2
                if "SyntaxError" in out or "ModuleNotFoundError" in out:
                    return 0
                return 1

            best_cand, best_err = (cand1, out1) if score_failure(out1) >= score_failure(out2) else (cand2, out2)

            repair_prompt = (
                f"The following Python solution failed validation tests.\n\n"
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Current Code:\n```python\n{best_cand}\n```\n\n"
                f"Error:\n{best_err}\n\n"
                "Fix the error, satisfy all requirements, and return ONLY one repaired ```python ... ``` block."
            )
            raw_repaired = client.generate(repair_prompt, usage=trace.usage)
            repaired_cand = extract_python_code(raw_repaired)
            turns += 1

            trace.final_solution = repaired_cand if repaired_cand.strip() else best_cand

        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace