import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class DualCandidateRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="DualCandidateRepairHarness")
        turns = 0

        # 1. Generate primary candidate solution
        prompt1 = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Ensure the function signature and behavior strictly match the description.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        raw1 = client.generate(prompt1, usage=trace.usage)
        cand1 = extract_python_code(raw1)
        turns += 1

        # 2. Generate alternative candidate solution focusing on edge cases
        prompt2 = (
            "Write an alternative complete, self-contained Python solution (with all imports) for the task below.\n"
            "Pay special attention to edge cases, precise return types, exception handling, and side effects.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        raw2 = client.generate(prompt2, usage=trace.usage)
        cand2 = extract_python_code(raw2)
        turns += 1

        # 3. Generate self-contained verification assertions
        test_prompt = (
            f"Task description:\n{row.instruction_prompt}\n\n"
            "Write 2-4 concise unit tests using `assert` statements to verify the solution function.\n"
            "Wrap assertions inside a `def run_tests():` function and call `run_tests()` at the end.\n"
            "Do not reimplement the solution. Return ONLY one ```python ... ``` block."
        )
        test_raw = client.generate(test_prompt, usage=trace.usage)
        test_code = extract_python_code(test_raw)
        turns += 1

        if "run_tests()" not in test_code and "def run_tests" in test_code:
            test_code += "\nrun_tests()\n"

        # Evaluate candidates against generated assertions
        ok1, out1 = run_python_sandbox(f"{cand1}\n\n{test_code}", timeout_sec=8) if test_code else run_python_sandbox(cand1, timeout_sec=5)
        ok2, out2 = run_python_sandbox(f"{cand2}\n\n{test_code}", timeout_sec=8) if test_code else run_python_sandbox(cand2, timeout_sec=5)

        if ok1:
            trace.final_solution = cand1
        elif ok2:
            trace.final_solution = cand2
        else:
            # Check baseline syntax and runtime validity
            ok1_base, _ = run_python_sandbox(cand1, timeout_sec=5)
            ok2_base, _ = run_python_sandbox(cand2, timeout_sec=5)

            if ok2_base and not ok1_base:
                stronger_cand, err = cand2, out2
                base_ok = ok2_base
            else:
                stronger_cand, err = cand1, out1
                base_ok = ok1_base

            # 4. Repair the stronger candidate using the test failure trace
            repair_prompt = (
                f"Task description:\n{row.instruction_prompt}\n\n"
                f"Candidate code:\n```python\n{stronger_cand}\n```\n\n"
                f"Error encountered during test run:\n{err[:1500]}\n\n"
                "Fix the bugs and write the complete, self-contained Python solution (with all imports).\n"
                "Return ONLY one ```python ... ``` block."
            )
            repair_raw = client.generate(repair_prompt, usage=trace.usage)
            repaired_cand = extract_python_code(repair_raw)
            turns += 1

            ok_rep, _ = run_python_sandbox(f"{repaired_cand}\n\n{test_code}", timeout_sec=8) if test_code else (False, "")
            ok_rep_base, _ = run_python_sandbox(repaired_cand, timeout_sec=5)

            if ok_rep or ok_rep_base or not base_ok:
                trace.final_solution = repaired_cand or stronger_cand
            else:
                trace.final_solution = stronger_cand

        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace