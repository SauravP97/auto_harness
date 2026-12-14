import time
from data_classes import DataSetRow, TaskTrace, TokenUsage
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
        turns = 0

        # 1. Generate candidate 1
        p1 = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        c1 = extract_python_code(client.generate(p1, usage=trace.usage))
        turns += 1

        # 2. Generate candidate 2 with focus on defensive typing & edge cases
        p2 = (
            "Write an alternative, self-contained Python solution (with all imports) for the task below.\n"
            "Ensure defensive handling of edge cases, column names, index alignments, and input types.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        c2 = extract_python_code(client.generate(p2, usage=trace.usage))
        turns += 1

        # 3. Generate edge-case assertions
        p_tests = (
            "Write concise Python unit test assertions (using `assert`) to verify the implementation "
            "for the task below. Include typical inputs and boundary edge cases.\n"
            "Do NOT implement the solution function, only call it and test it.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        tests = extract_python_code(client.generate(p_tests, usage=trace.usage))
        turns += 1

        # Sandbox verification against generated assertions
        ok1, out1 = run_python_sandbox(f"{c1}\n\n{tests}", timeout_sec=6)
        ok2, out2 = run_python_sandbox(f"{c2}\n\n{tests}", timeout_sec=6)

        if ok1:
            trace.final_solution = c1
        elif ok2:
            trace.final_solution = c2
        else:
            # Rank candidates: prioritize code that executes cleanly or reaches assertion logic
            def score(cand: str, out: str) -> int:
                pts = 0
                if "AssertionError" in out:
                    pts += 3
                elif "Traceback" not in out:
                    pts += 2
                standalone_ok, _ = run_python_sandbox(cand, timeout_sec=4)
                if standalone_ok:
                    pts += 2
                return pts

            best_cand, best_out = (c1, out1) if score(c1, out1) >= score(c2, out2) else (c2, out2)

            # 4. Repair the stronger candidate using failure feedback
            repair_prompt = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"A candidate solution failed validation.\n"
                f"Candidate code:\n```python\n{best_cand}\n```\n\n"
                f"Error trace:\n{best_out[-1000:]}\n\n"
                "Fix all bugs and return ONLY the complete corrected Python code in one ```python ... ``` block."
            )
            repaired = extract_python_code(client.generate(repair_prompt, usage=trace.usage))
            turns += 1

            rep_ok, _ = run_python_sandbox(f"{repaired}\n\n{tests}", timeout_sec=6)
            if rep_ok:
                trace.final_solution = repaired
            else:
                rep_valid, _ = run_python_sandbox(repaired, timeout_sec=4)
                best_valid, _ = run_python_sandbox(best_cand, timeout_sec=4)
                if rep_valid:
                    trace.final_solution = repaired
                elif best_valid:
                    trace.final_solution = best_cand
                else:
                    trace.final_solution = repaired or best_cand

        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace