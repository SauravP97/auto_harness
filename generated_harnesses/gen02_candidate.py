from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
import time


class VerifiedPlanningHarness(AgenticHarness):
    """
    A harness that implements a plan-execute-verify-repair cycle.
    1. Planning: Identifies imports, edge cases, and exact return/error formats.
    2. Implementation: Generates solution with internal self-tests.
    3. Verification: Runs the code in a sandbox.
    4. Repair/Cleanup: Fixes errors or strips test code for the final solution.
    """

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="VerifiedPlanningHarness",
        )

        # Turn 1: Planning and Analysis
        # Focusing on "EXACT strings" to address failures like BigCodeBench/13
        plan_prompt = (
            f"Task: {row.instruction_prompt}\n"
            f"Required Libraries: {row.libs}\n\n"
            "Analyze the requirements. Identify:\n"
            "1. All necessary imports.\n"
            "2. Specific logic for edge cases (e.g., empty inputs, connection failures).\n"
            "3. Precise requirements for exception messages or return types.\n"
            "Provide a concise implementation plan."
        )
        plan = client.generate(plan_prompt, usage=trace.usage)

        # Turn 2: Implementation with Self-Testing
        coding_prompt = (
            f"Plan: {plan}\n\nTask: {row.instruction_prompt}\n"
            "Write the complete Python solution. At the end of the code, include a "
            "simple `verify_internal()` function with `assert` statements checking "
            "edge cases and specific error strings identified in the plan. "
            "Call `verify_internal()` at the bottom. Return ONLY one ```python ... ``` block."
        )
        raw_initial = client.generate(coding_prompt, usage=trace.usage)
        initial_code = extract_python_code(raw_initial)

        # Sandbox execution to catch runtime errors or assertion failures
        success, sandbox_output = run_python_sandbox(initial_code)
        trace.turns_used = 2

        # Turn 3: Repair or Cleanup
        if not success:
            # If the sandbox failed (assertion error or crash), ask for a fix
            repair_prompt = (
                f"The following code failed verification:\n{initial_code}\n"
                f"Error details:\n{sandbox_output}\n"
                "Fix the code. Ensure all imports are included and exception messages match "
                "the task requirements EXACTLY. Return ONLY the fixed ```python ... ``` block (without tests)."
            )
            raw_final = client.generate(repair_prompt, usage=trace.usage)
            trace.final_solution = extract_python_code(raw_final)
            trace.turns_used += 1
        else:
            # If successful, strip the internal test logic to keep the solution clean
            cleanup_prompt = (
                f"The code is correct:\n{initial_code}\n"
                "Remove the `verify_internal()` function and any test calls. "
                "Return ONLY the clean solution in a ```python ... ``` block."
            )
            raw_final = client.generate(cleanup_prompt, usage=trace.usage)
            extracted = extract_python_code(raw_final)
            # Fallback to initial_code if extraction fails
            trace.final_solution = extracted if extracted else initial_code
            trace.turns_used += 1

        trace.latency_sec = round(time.time() - t0, 2)
        return trace
