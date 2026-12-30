import ast
import re
import time

from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code


class MinimalOneShotHarness(AgenticHarness):
    """Minimalist one-call harness that simplifies framing and preserves natural coding."""

    @staticmethod
    def _clean_instruction(instruction: str) -> str:
        text = instruction.strip()
        if text.endswith("``") and not text.endswith("```"):
            text += "`"
        return text

    @staticmethod
    def _is_valid_python(code: str) -> bool:
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def _select_solution(self, raw: str, instruction: str) -> str:
        primary = extract_python_code(raw)
        func_matches = re.findall(r"def\s+(\w+)\s*\(", instruction)
        if not func_matches:
            return primary or raw.strip()

        target_func = func_matches[-1]
        func_pattern = rf"\bdef\s+{re.escape(target_func)}\s*\("
        if primary and re.search(func_pattern, primary) and self._is_valid_python(primary):
            return primary

        blocks = [
            block.strip()
            for block in re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL)
            if block.strip()
        ]
        for block in reversed(blocks):
            if re.search(func_pattern, block) and self._is_valid_python(block):
                return block
        for block in reversed(blocks):
            if re.search(func_pattern, block):
                return block

        return primary or raw.strip()

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="MinimalOneShotHarness",
        )
        instruction = self._clean_instruction(row.instruction_prompt)
        prompt = (
            f"{instruction}\n\n"
            "Keep the implementation concise, direct, and faithful to the specification and starter code. "
            "Handle edge cases cleanly without adding unrequested behavior. "
            "Put the final self-contained solution in a ```python ... ``` block."
        )
        raw = client.generate(prompt, usage=trace.usage)
        trace.final_solution = self._select_solution(raw, instruction)
        trace.turns_used = 1
        trace.latency_sec = round(time.time() - t0, 2)
        return trace