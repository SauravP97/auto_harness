from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
import time


class OneShotHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id, model=client.model, harness_name="OneShotHarness"
        )
        prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{row.instruction_prompt}\n"
        )
        raw = client.generate(prompt, usage=trace.usage)
        trace.final_solution = extract_python_code(raw)
        trace.turns_used = 1
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
