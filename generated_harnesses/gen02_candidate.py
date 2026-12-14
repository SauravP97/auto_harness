import time
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class PreCheckTestRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="PreCheckTestRepairHarness",
        )

        libs_hint = f"\nRelevant libraries: {', '.join(row.libs)}" if row.libs else ""

        # Turn 1: Pre-coding contract & edge-case analysis
        prompt_analysis = (
            "Analyze the following Python task before implementation.\n"
            f"{libs_hint}\n"
            f"Task:\n{row.instruction_prompt}\n\n"
            "Provide a concise specification:\n"
            "1. Required imports and third-party dependencies\n"
            "2. Exact function signature, argument types, and return type/shape\n"
            "3. Explicit edge cases and error handling (e.g. empty inputs, invalid types/values raising ValueError/TypeError)\n"
            "4. Core algorithm and step-by-step logic\n"
        )
        raw_analysis = client.generate(prompt_analysis, usage=trace.usage)
        turns = 1

        # Turn 2: Generate complete solution based on the analysis
        prompt_sol = (
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Pre-coding Analysis:\n{raw_analysis}\n\n"
            "Write a complete, self-contained Python solution (including all necessary imports).\n"
            "Implement `task_func` adhering strictly to all return types, edge cases, and exception specifications.\n"
            "Return ONLY one ```python ... ``` block containing the code.\n"
        )
        raw_sol = client.generate(prompt_sol, usage=trace.usage)
        sol_code = extract_python_code(raw_sol)
        turns += 1

        # Turn 3: Generate concise self-tests targeting contract and edge cases
        prompt_tests = (
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Solution:\n```python\n{sol_code}\n```\n\n"
            "Write exactly 3 concise assert-based tests for `task_func`.\n"
            "Cover standard execution, expected output type/structure, and edge/validation cases.\n"
            "Return ONLY one ```python ... ``` block containing the test assertions."
        )
        raw_tests = client.generate(prompt_tests, usage=trace.usage)
        test_code = extract_python_code(raw_tests)
        turns += 1

        # Execute solution with self-tests in sandbox
        combined_code = f"{sol_code}\n\n{test_code}"
        success, output = run_python_sandbox(combined_code, timeout_sec=10)

        # Turn 4: Error-guided repair if execution fails
        if not success:
            prompt_repair = (
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Current Solution:\n```python\n{sol_code}\n```\n\n"
                f"Tests:\n```python\n{test_code}\n```\n\n"
                f"Execution Error:\n{output}\n\n"
                "Fix the bug in the solution. Ensure all imports, exact return shapes, and exception requirements are met.\n"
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