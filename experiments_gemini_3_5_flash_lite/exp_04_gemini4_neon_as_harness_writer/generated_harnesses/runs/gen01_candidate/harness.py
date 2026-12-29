import ast
import re
import time

from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


def _extract_solution(text: str) -> str:
    """Extract the complete Python solution block, safely handling brief reasoning."""
    blocks = re.findall(
        r"```(?:python|py)?\s*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if len(blocks) <= 1:
        return extract_python_code(text)

    valid_def_blocks: list[str] = []
    valid_blocks: list[str] = []
    for block in blocks:
        code = block.strip()
        if not code:
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        valid_blocks.append(code)
        if any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            for node in tree.body
        ):
            valid_def_blocks.append(code)

    if valid_def_blocks:
        return max(valid_def_blocks, key=len)
    if valid_blocks:
        return max(valid_blocks, key=len)
    return extract_python_code(text)


class MinimalistOneShotHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="MinimalistOneShotHarness",
        )
        prompt = (
            f"{row.instruction_prompt.strip()}\n\n"
            "Before coding, briefly consider the exact input/output contract, starter imports, "
            "and edge cases (including empty or degenerate inputs). Keep the solution direct and "
            "faithful to the specification without adding unrequested behavior or extra exceptions, "
            "and provide the complete self-contained code in a single ```python ... ``` block."
        )
        raw = client.generate(prompt, usage=trace.usage)
        trace.final_solution = _extract_solution(raw)
        trace.turns_used = 1
        trace.latency_sec = round(time.time() - t0, 2)
        return trace