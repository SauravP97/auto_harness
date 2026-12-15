import time
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class SelfTestRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SelfTestRepairHarness",
        )

        # 1. Generate initial solution
        gen_prompt = (
            "Write a complete, self-contained Python solution (with all necessary imports) "
            "for the task below. Ensure exact function signature and expected behavior.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        raw_sol = client.generate(gen_prompt, usage=trace.usage)
        solution = extract_python_code(raw_sol) or raw_sol.strip()
        trace.turns_used = 1

        # 2. Generate 3 concise self-tests
        test_prompt = (
            f"Task description:\n{row.instruction_prompt}\n\n"
            "Write 3 concise self-tests verifying `task_func` against the requirements.\n"
            "- Assume `task_func` and its dependencies are already imported and in scope.\n"
            "- Do not import `task_func`.\n"
            "- Use standard `assert` statements.\n"
            "Return ONLY executable test code in one ```python ... ``` block."
        )
        raw_tests = client.generate(test_prompt, usage=trace.usage)
        tests = extract_python_code(raw_tests)
        trace.turns_used += 1

        # 3. Execute self-tests in sandbox
        runner_code = f"{solution}\n\n{tests}" if tests.strip() else solution
        success, output = run_python_sandbox(runner_code, timeout_sec=10)

        # 4. Error-guided repair if tests failed
        if not success:
            err_msg = output[-2000:] if len(output) > 2000 else output
            repair_prompt = (
                f"Task description:\n{row.instruction_prompt}\n\n"
                f"Current solution:\n```python\n{solution}\n```\n\n"
                f"Execution failed with error:\n```\n{err_msg}\n```\n\n"
                "Fix all issues and provide a corrected, complete, self-contained Python solution.\n"
                "Return ONLY one ```python ... ``` block."
            )
            raw_repaired = client.generate(repair_prompt, usage=trace.usage)
            repaired_sol = extract_python_code(raw_repaired)
            if repaired_sol.strip():
                solution = repaired_sol
            trace.turns_used += 1

        trace.final_solution = solution
        trace.latency_sec = round(time.time() - t0, 2)
        return trace