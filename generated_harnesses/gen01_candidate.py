from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
import time

class SelfCorrectingHarness(AgenticHarness):
    """
    An improved harness that uses self-generated test cases and sandbox feedback 
    to perform an error-guided repair on the model's output.
    """
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        start_time = time.time()
        trace = TaskTrace(
            task_id=row.task_id, 
            model=client.model, 
            harness_name="SelfCorrectingHarness"
        )
        
        # Turn 1: Initial Generation with 3 concise self-tests
        # We explicitly mention the expected libraries to minimize import errors.
        prompt = (
            f"Task: {row.instruction_prompt}\n\n"
            f"Allowed Libraries: {', '.join(row.libs) if row.libs else 'Standard library'}\n"
            "Requirements:\n"
            "1. Write a complete, self-contained Python solution including all imports.\n"
            "2. At the end of your code, include exactly 3 concise 'assert' statements that verify the logic.\n"
            "3. Provide ONLY one ```python ... ``` code block.\n"
        )
        
        raw_output = client.generate(prompt, usage=trace.usage)
        current_code = extract_python_code(raw_output)
        trace.turns_used = 1
        
        # Validation Step: Execute in sandbox
        success, logs = run_python_sandbox(current_code)
        
        # Turn 2: Error-guided Repair
        # If the sandbox execution fails (either syntax error, logic error, or import error), 
        # we provide the feedback to the model for a single correction.
        if not success:
            repair_prompt = (
                f"The following code failed verification:\n\n```python\n{current_code}\n```\n\n"
                f"Execution Error:\n{logs}\n\n"
                "Instructions:\n"
                "1. Fix the error while ensuring all required libraries are correctly imported.\n"
                "2. Ensure the code still contains the logic to pass the internal tests.\n"
                "3. Return ONLY the corrected ```python ... ``` code block."
            )
            
            repair_output = client.generate(repair_prompt, usage=trace.usage)
            current_code = extract_python_code(repair_output)
            trace.turns_used += 1
            
        # Record final solution and performance metrics
        trace.final_solution = current_code
        trace.latency_sec = round(time.time() - start_time, 2)
        
        return trace