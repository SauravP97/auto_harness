import time
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class DualCandidateVerifyHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="DualCandidateVerifyHarness",
        )

        libs_str = ", ".join(row.libs) if row.libs else "standard library"

        prompt1 = (
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Allowed Libraries: {libs_str}\n\n"
            "Write a complete, self-contained Python solution (including all imports).\n"
            "- Strictly match all function/class signatures, return types, and exact string literals.\n"
            "- Only provide definitions; do not run example calls.\n"
            "Return ONLY one ```python ... ``` block."
        )
        raw1 = client.generate(prompt1, usage=trace.usage)
        code1 = extract_python_code(raw1) or raw1
        turns = 1

        prompt2 = (
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Allowed Libraries: {libs_str}\n\n"
            "Write an alternative, highly robust Python implementation for this task.\n"
            "- Handle edge cases (empty inputs, out-of-bound values) and raise ValueError/TypeError where appropriate.\n"
            "- Match exact strings, dictionary keys, column names, and plot titles/labels.\n"
            "- Clean up any created temporary files/resources.\n"
            "Return ONLY one ```python ... ``` block."
        )
        raw2 = client.generate(prompt2, usage=trace.usage)
        code2 = extract_python_code(raw2) or raw2
        turns += 1

        test_prompt = (
            f"Task:\n{row.instruction_prompt}\n\n"
            "Write concise Python test assertions to verify any implementation of this task.\n"
            "- Assume task functions/classes are already defined and in scope.\n"
            "- Include basic test cases, boundary/edge conditions, and invalid inputs raising expected exceptions.\n"
            "- Use simple `assert` statements and `try...except` blocks.\n"
            "- Do not re-implement the task logic. Do not make external network requests.\n"
            "Return ONLY a ```python ... ``` block with test execution code."
        )
        raw_test = client.generate(test_prompt, usage=trace.usage)
        test_code = extract_python_code(raw_test) or ""
        turns += 1

        if test_code:
            try:
                compile(test_code, "<test>", "exec")
            except Exception:
                test_code = ""

        def evaluate(code: str) -> tuple[int, str]:
            if not code.strip():
                return -1, "Empty code"
            ok, err = run_python_sandbox(code)
            if not ok:
                return 0, err
            if not test_code:
                return 50, ""
            tok, terr = run_python_sandbox(code + "\n\n" + test_code)
            if tok:
                return 100, ""
            return (40 if "AssertionError" in terr else 25), terr

        score1, err1 = evaluate(code1)
        score2, err2 = evaluate(code2)

        if score1 == 100:
            best_code = code1
        elif score2 == 100:
            best_code = code2
        else:
            best_code, best_err = (code1, err1) if score1 >= score2 else (code2, err2)
            if turns < 4 and best_err:
                repair_prompt = (
                    f"Task:\n{row.instruction_prompt}\n\n"
                    f"Candidate Solution:\n```python\n{best_code}\n```\n\n"
                    f"Execution Error / Test Failure:\n```\n{best_err[:1500]}\n```\n\n"
                    "Fix the implementation to resolve the failure.\n"
                    "- Preserve exact function/class names, signatures, string literals, and return types.\n"
                    "- Ensure appropriate exceptions (e.g. ValueError) are raised for invalid inputs.\n"
                    "Return ONLY the complete updated Python code in a single ```python ... ``` block."
                )
                repaired_raw = client.generate(repair_prompt, usage=trace.usage)
                turns += 1
                repaired_code = extract_python_code(repaired_raw) or repaired_raw
                rep_score, _ = evaluate(repaired_code)
                if rep_score >= max(score1, score2):
                    best_code = repaired_code

        trace.final_solution = best_code or code1 or code2
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace