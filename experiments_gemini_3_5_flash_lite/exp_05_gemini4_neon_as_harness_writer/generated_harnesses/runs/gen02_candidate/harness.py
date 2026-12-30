import ast
import re
import time

from auto_harness_with_tools import parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class SpecDecompositionHarness(AgenticHarness):
    """Decomposes the problem specification into explicit functional requirements before generating code."""

    @staticmethod
    def _clean_instruction(instruction: str) -> str:
        text = instruction.strip()
        if text.endswith("``") and not text.endswith("```"):
            text += "`"
        return text

    @staticmethod
    def _check_syntax(code: str) -> tuple[bool, str]:
        if not code or not code.strip():
            return False, "Empty solution generated."
        try:
            ast.parse(code)
            return True, ""
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"

    def _select_solution(self, raw: str, instruction: str) -> str:
        primary = extract_python_code(raw)
        func_matches = re.findall(r"def\s+(\w+)\s*\(", instruction)
        if not func_matches:
            return primary or raw.strip()

        target_func = func_matches[-1]
        func_pattern = rf"\bdef\s+{re.escape(target_func)}\s*\("

        if primary and re.search(func_pattern, primary) and self._check_syntax(primary)[0]:
            return primary

        blocks = [
            block.strip()
            for block in re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL)
            if block.strip()
        ]
        for block in reversed(blocks):
            if re.search(func_pattern, block) and self._check_syntax(block)[0]:
                return block
        for block in reversed(blocks):
            if re.search(func_pattern, block):
                return block

        return primary or raw.strip()

    @staticmethod
    def _build_spec_prompt(instruction: str, libs: list[str]) -> str:
        libs_line = ", ".join(libs) if libs else "Python standard library"
        return (
            "Analyze the programming task below and decompose its specification into explicit, "
            "structured functional requirements.\n"
            "Derive every requirement strictly from the problem description, notes, examples/doctests, "
            "starter code (imports, constants, function signature, default arguments, type hints), "
            "and listed libraries.\n"
            "Do NOT write the solution code yet, and do NOT invent undocumented requirements or extra exceptions.\n\n"
            f"Listed libraries: {libs_line}\n\n"
            f"Task specification:\n{instruction}\n\n"
            "Provide a concise specification with these exact sections:\n"
            "1. **Starter Code Contract**: Exact function name, parameters, defaults, provided constants, "
            "and imported symbols, noting how each provided import/constant informs the expected behavior.\n"
            "2. **Input Types and Constraints**: Expected parameter types, data shapes, and constraints. "
            "Where an input representation is under-specified (e.g., alternative container or date/string formats), "
            "explicitly flag the ambiguity so the implementation accepts valid standard forms flexibly rather than "
            "over-restricting.\n"
            "3. **Expected Return Types and Structures**: Exact return types, tuple ordering, dictionary keys, "
            "column names/dtypes, exact literal strings/titles/labels (quoted verbatim when specified), "
            "and exact input-output behavior shown in any examples.\n"
            "4. **Explicit Exception Handling Requirements**: ONLY exceptions explicitly required by the prompt "
            "and their exact trigger conditions. If none are mentioned, state 'None specified' and note not to "
            "invent unrequested exceptions.\n"
            "5. **Required Side Effects**: Required file/directory operations, archiving, deletion, process actions, "
            "or plotting outputs.\n"
            "6. **Boundary Conditions**: Empty inputs, zero/single elements, no-match results, scalar vs collection "
            "values, missing optional arguments, or sizes exceeding fixed pools, with the safe spec-faithful behavior "
            "for each.\n"
        )

    @staticmethod
    def _build_code_prompt(instruction: str, spec_text: str) -> str:
        spec_section = (
            f"\n=== STRUCTURED FUNCTIONAL SPECIFICATION ===\n{spec_text}\n"
            if spec_text.strip()
            else ""
        )
        return (
            "Write a complete, self-contained Python solution (including all necessary imports and starter constants) "
            "for the task below.\n"
            "Follow both the original task and the structured functional specification faithfully:\n"
            "- Preserve the exact function signature, parameter names, defaults, and starter constants.\n"
            "- Satisfy all specified input constraints, return types/structures, exact strings/keys/labels, "
            "side effects, explicit exceptions, and boundary conditions.\n"
            "- Do NOT invent exceptions or restrictive checks that are not required by the specification.\n"
            "- When generating plots without explicitly specified title/axis text, include clear standard labels and title.\n"
            "- Do NOT include example calls, test harnesses, or `if __name__ == '__main__'` blocks.\n"
            "Return ONLY one ```python ... ``` code block.\n\n"
            f"=== ORIGINAL TASK ===\n{instruction}\n"
            f"{spec_section}"
        )

    @staticmethod
    def _build_repair_prompt(
        instruction: str, spec_text: str, broken_code: str, error_msg: str
    ) -> str:
        spec_section = (
            f"\n=== STRUCTURED FUNCTIONAL SPECIFICATION ===\n{spec_text}\n"
            if spec_text.strip()
            else ""
        )
        return (
            "The Python solution below failed syntax or module-import validation.\n"
            "Fix the error while strictly preserving compliance with the task and structured specification.\n"
            "Do NOT include example calls, test harnesses, or `if __name__ == '__main__'` blocks.\n"
            "Return ONLY one complete, self-contained ```python ... ``` code block.\n\n"
            f"=== ORIGINAL TASK ===\n{instruction}\n"
            f"{spec_section}\n"
            f"=== FAILING CODE ===\n```python\n{broken_code}\n```\n\n"
            f"=== VALIDATION ERROR ===\n{error_msg}\n"
        )

    def _validate_definition(self, code: str) -> tuple[bool, str]:
        syntax_ok, syntax_err = self._check_syntax(code)
        if not syntax_ok:
            return False, syntax_err
        run_ok, run_err = run_python_sandbox(code, timeout_sec=10)
        if not run_ok:
            return False, f"Definition/import execution error: {run_err}"
        return True, ""

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SpecDecompositionHarness",
        )
        instruction = self._clean_instruction(row.instruction_prompt)
        libs = parse_libs_field(row.libs) or []
        calls = 0

        # Call 1: Decompose the problem specification into explicit functional requirements.
        spec_prompt = self._build_spec_prompt(instruction, libs)
        spec_text = client.generate(
            spec_prompt, usage=trace.usage, max_output_tokens=1536
        ).strip()
        calls += 1

        # Call 2: Generate the solution from the task and structured specification.
        code_prompt = self._build_code_prompt(instruction, spec_text)
        raw_solution = client.generate(
            code_prompt, usage=trace.usage, max_output_tokens=8192
        )
        calls += 1
        solution = self._select_solution(raw_solution, instruction)

        # Lightweight validation: check syntax and module-level imports/definitions only.
        valid, err_msg = self._validate_definition(solution)
        if not valid:
            trace.error_history.append(err_msg)
            # Call 3 (conditional): Targeted repair only when syntax/import validation fails.
            repair_prompt = self._build_repair_prompt(
                instruction, spec_text, solution, err_msg
            )
            raw_repaired = client.generate(
                repair_prompt, usage=trace.usage, max_output_tokens=8192
            )
            calls += 1
            repaired = self._select_solution(raw_repaired, instruction)
            repaired_valid, repaired_err = self._validate_definition(repaired)
            if repaired_valid:
                solution = repaired
            else:
                trace.error_history.append(repaired_err)
                # Prefer syntactically valid repaired code only if the original had a syntax error.
                if not self._check_syntax(solution)[0] and self._check_syntax(repaired)[0]:
                    solution = repaired

        trace.final_solution = solution
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace