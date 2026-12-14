from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
import time


class VerifiedAgentHarness(AgenticHarness):
    """
    An agentic harness that uses planning, initial generation, and sandbox-based 
    verification to ensure imports and syntax are correct before final submission.
    """

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="VerifiedAgentHarness")
        
        # 1. Planning Step: Focus on imports, edge cases, and types
        plan_prompt = (
            f"Task: {row.instruction_prompt}\n\n"
            f"Pre-installed Libraries: {row.libs}\n"
            "Analyze the task. List required imports (ensuring they match pre-installed libraries), "
            "identify edge cases (e.g., empty inputs, specific data types), and define the expected return type."
        )
        plan = client.generate(plan_prompt, usage=trace.usage)

        # 2. Generation Step: Produce the solution
        gen_prompt = (
            f"Plan: {plan}\n\n"
            "Write a complete, self-contained Python solution (with all imports) for the task.\n"
            "Ensure the code is robust and handles the edge cases mentioned in the plan.\n"
            "Return ONLY one ```python ... ``` block."
        )
        raw_code = client.generate(gen_prompt, usage=trace.usage)
        solution = extract_python_code(raw_code)
        trace.turns_used = 2

        # 3. Verification & Repair Step: Use sandbox to check for syntax and import errors
        # If the code defines a function but doesn't call it, the sandbox checks imports/syntax.
        success, logs = run_python_sandbox(solution)
        if not success:
            repair_prompt = (
                f"The following code failed execution/import check:\n\n```python\n{solution}\n```\n\n"
                f"Error details:\n{logs}\n\n"
                "Fix the code and return the complete, corrected ```python ... ``` block."
            )
            raw_code = client.generate(repair_prompt, usage=trace.usage)
            solution = extract_python_code(raw_code)
            trace.turns_used += 1

        trace.final_solution = solution
        trace.latency_sec = round(time.time() - t0, 2)
        return trace