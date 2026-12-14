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

        libs_hint = f"\nRelevant libraries: {', '.join(row.libs)}" if row.libs else ""

        # Turn 1: Pre-coding analysis of imports, return types, and edge cases
        prompt_spec = (
            f"Task:\n{row.instruction_prompt}\n{libs_hint}\n\n"
            "Analyze the requirements before writing code:\n"
            "1. Required imports and library functions.\n"
            "2. Exact return type, format, columns, or structure.\n"
            "3. Critical edge cases (empty inputs, missing keys/columns, boundary conditions, "
            "and exceptions like ValueError to raise).\n"
            "Provide a concise, direct analysis."
        )
        spec = client.generate(prompt_spec, usage=trace.usage)
        turns = 1

        # Turn 2: Generate solution adhering to specification
        prompt_sol = (
            f"Task:\n{row.instruction_prompt}\n{libs_hint}\n\n"
            f"Requirements Analysis:\n{spec}\n\n"
            "Write a complete, self-contained Python solution implementing `task_func`.\n"
            "Include all required imports and carefully handle the edge cases and return types identified.\n"
            "Return ONLY one ```python ... ``` block containing the code."
        )
        raw_sol = client.generate(prompt_sol, usage=trace.usage)
        sol_code = extract_python_code(raw_sol)
        turns += 1

        # Turn 3: Generate concise self-tests covering normal and edge cases
        prompt_tests = (
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Solution:\n```python\n{sol_code}\n```\n\n"
            "Write 3 concise assert statements to test `task_func`.\n"
            "Verify return types, valid executions, and edge cases specified in the task.\n"
            "Return ONLY one ```python ... ``` block containing the test assertions."
        )
        raw_tests = client.generate(prompt_tests, usage=trace.usage)
        test_code = extract_python_code(raw_tests)
        turns += 1

        # Run verification in sandbox
        combined_code = f"{sol_code}\n\n{test_code}" if test_code.strip() else sol_code
        success, output = run_python_sandbox(combined_code, timeout_sec=10)

        # Turn 4: Repair if execution or assertions fail
        if not success:
            prompt_repair = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Current Solution:\n```python\n{sol_code}\n```\n\n"
                f"Execution Output / Error:\n{output}\n\n"
                "Fix the bug in `task_func`. Ensure all required imports, return types, and "
                "edge case behaviors (e.g. raising expected exceptions) are correctly implemented.\n"
                "Return ONLY one ```python ... ``` block containing the complete, corrected Python solution."
            )
            raw_repair = client.generate(prompt_repair, usage=trace.usage)
            repaired_code = extract_python_code(raw_repair)
            turns += 1

            if repaired_code.strip():
                sol_code = repaired_code

        trace.final_solution = sol_code
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace