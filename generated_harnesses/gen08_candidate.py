import time
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class SpecGuidedRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SpecGuidedRepairHarness",
        )

        libs_hint = f"Libraries available/required: {', '.join(row.libs)}\n" if row.libs else ""

        # Step 1: Pre-coding specification analysis
        plan_prompt = (
            f"Task:\n{row.instruction_prompt}\n\n"
            f"{libs_hint}"
            "Analyze the requirements before writing code:\n"
            "1. List all necessary module and function imports.\n"
            "2. Identify the target function name, input arguments, and expected return type/structure.\n"
            "3. Identify side effects (e.g., file paths, plot elements, subprocess commands).\n"
            "4. Highlight critical edge cases and exact error/return messages.\n"
            "Keep the analysis direct, concise, and focused on implementation details."
        )
        analysis = client.generate(plan_prompt, usage=trace.usage)

        # Step 2: Implementation guided by analysis
        sol_prompt = (
            f"Task:\n{row.instruction_prompt}\n\n"
            f"{libs_hint}"
            f"Specification Analysis:\n{analysis}\n\n"
            "Write a complete, self-contained Python solution (including all imports) that strictly fulfills the specification.\n"
            "Return ONLY one ```python ... ``` block."
        )
        raw_sol = client.generate(sol_prompt, usage=trace.usage)
        sol_code = extract_python_code(raw_sol)

        # Step 3: Generate self-verification tests
        test_prompt = (
            f"Task description:\n{row.instruction_prompt}\n\n"
            "Write 2-3 concise unit tests using `assert` to verify the function's return type, values, and edge cases.\n"
            "Assume the function and imports are already in scope. Do not re-define the function.\n"
            "Return ONLY one ```python ... ``` block containing test assertions."
        )
        raw_tests = client.generate(test_prompt, usage=trace.usage)
        test_code = extract_python_code(raw_tests)

        # Step 4: Verify and repair if tests fail
        test_runner = f"{sol_code}\n\n{test_code}" if test_code.strip() else sol_code
        passed, output = run_python_sandbox(test_runner, timeout_sec=10)

        if not passed:
            test_section = (
                f"Tests executed:\n```python\n{test_code}\n```\n\n"
                if test_code.strip()
                else ""
            )
            repair_prompt = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Implementation:\n```python\n{sol_code}\n```\n\n"
                f"{test_section}"
                f"Execution Output / Traceback:\n{output[-2000:]}\n\n"
                "Fix the bug and provide the complete, self-contained Python solution (with all imports).\n"
                "Ensure edge cases, exact return types, and expected side effects are handled correctly.\n"
                "Return ONLY one ```python ... ``` block containing the repaired solution (without test code)."
            )
            raw_repair = client.generate(repair_prompt, usage=trace.usage)
            repaired_sol = extract_python_code(raw_repair)
            trace.final_solution = repaired_sol if repaired_sol.strip() else sol_code
            trace.turns_used = 4
        else:
            trace.final_solution = sol_code
            trace.turns_used = 3

        trace.latency_sec = round(time.time() - t0, 2)
        return trace