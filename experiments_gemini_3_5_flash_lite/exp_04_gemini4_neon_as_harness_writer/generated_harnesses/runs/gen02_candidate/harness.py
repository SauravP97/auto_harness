import ast
import re
import time
from typing import Any

from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
from auto_harness_with_tools import introspect_libs, parse_libs_field


def _truncate_text(text: str, max_chars: int = 2500) -> str:
    """Truncate text cleanly at a line boundary if it exceeds max_chars."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_nl = cut.rfind("\n")
    if last_nl > max_chars // 2:
        cut = cut[:last_nl]
    return cut.rstrip() + "\n... [truncated]"


def _extract_starter_signature(instruction_prompt: str) -> dict[str, Any] | None:
    """Parse the starter function signature from the instruction prompt if present."""
    blocks = re.findall(
        r"```(?:python|py)?[ \t]*\n(.*?)```",
        instruction_prompt,
        flags=re.DOTALL | re.IGNORECASE,
    )
    for block in reversed(blocks):
        if "def " not in block:
            continue
        tree = None
        for candidate in (block, block.rstrip() + "\n    pass\n"):
            try:
                tree = ast.parse(candidate)
                break
            except SyntaxError:
                continue
        if tree is None:
            continue
        func_nodes = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if not func_nodes:
            continue
        node = func_nodes[-1]
        return {
            "name": node.name,
            "posonlyargs": [a.arg for a in node.args.posonlyargs],
            "args": [a.arg for a in node.args.args],
            "kwonlyargs": [a.arg for a in node.args.kwonlyargs],
            "vararg": node.args.vararg.arg if node.args.vararg else None,
            "kwarg": node.args.kwarg.arg if node.args.kwarg else None,
            "num_defaults": len(node.args.defaults),
        }
    return None


def _extract_solution(text: str, expected_func_name: str | None = None) -> str:
    """Extract the most complete Python solution block from model output."""
    if not text:
        return ""
    blocks = re.findall(
        r"```(?:python|py)?[ \t]*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if len(blocks) <= 1:
        return extract_python_code(text).strip()

    matching_func_blocks: list[str] = []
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
        top_funcs = [
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if top_funcs:
            valid_def_blocks.append(code)
            if expected_func_name and expected_func_name in top_funcs:
                matching_func_blocks.append(code)

    if matching_func_blocks:
        return max(matching_func_blocks, key=len)
    if valid_def_blocks:
        return max(valid_def_blocks, key=len)
    if valid_blocks:
        return max(valid_blocks, key=len)
    return extract_python_code(text).strip()


def _check_static_contract(
    code: str, starter_sig: dict[str, Any] | None
) -> tuple[int, list[str]]:
    """Verify syntax and exact starter function signature preservation.

    Returns (severity_tier, issues) where 0=ok, 2=signature issue, 3=syntax/empty issue.
    """
    if not code.strip():
        return 3, ["Generated solution is empty."]

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return 3, [f"SyntaxError: {exc}"]

    if not starter_sig:
        return 0, []

    expected_name = starter_sig["name"]
    matching = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == expected_name
    ]
    if not matching:
        return 2, [f"Missing required top-level function definition '{expected_name}'."]

    node = matching[-1]
    actual = {
        "posonlyargs": [a.arg for a in node.args.posonlyargs],
        "args": [a.arg for a in node.args.args],
        "kwonlyargs": [a.arg for a in node.args.kwonlyargs],
        "vararg": node.args.vararg.arg if node.args.vararg else None,
        "kwarg": node.args.kwarg.arg if node.args.kwarg else None,
        "num_defaults": len(node.args.defaults),
    }

    issues: list[str] = []
    for key in ("posonlyargs", "args", "kwonlyargs", "vararg", "kwarg"):
        if actual[key] != starter_sig[key]:
            issues.append(
                f"Signature mismatch for '{expected_name}' ({key}): "
                f"expected {starter_sig[key]!r}, got {actual[key]!r}."
            )
    if actual["num_defaults"] < starter_sig["num_defaults"]:
        issues.append(
            f"Signature mismatch for '{expected_name}': expected at least "
            f"{starter_sig['num_defaults']} default value(s), got {actual['num_defaults']}."
        )

    if issues:
        return 2, issues
    return 0, []


def _check_module_loads(
    code: str, expected_func_name: str | None
) -> tuple[bool, str]:
    """Verify top-level imports and definitions execute cleanly in the sandbox."""
    script_lines = [
        "import os",
        "os.environ.setdefault('MPLBACKEND', 'Agg')",
        f"_src = {code!r}",
        "_ns = {'__name__': '_solution_module_check_'}",
        "exec(compile(_src, '<solution>', 'exec'), _ns)",
    ]
    if expected_func_name:
        script_lines.append(
            f"assert {expected_func_name!r} in _ns and callable(_ns[{expected_func_name!r}]), "
            f"'Expected callable {expected_func_name!r} is not defined at module level'"
        )
    return run_python_sandbox("\n".join(script_lines), timeout_sec=10)


def _evaluate_candidate(
    code: str, starter_sig: dict[str, Any] | None
) -> tuple[int, list[str]]:
    """Run deterministic checks and return (severity_tier, error_messages)."""
    static_tier, issues = _check_static_contract(code, starter_sig)
    if static_tier > 0:
        return static_tier, issues

    expected_name = starter_sig["name"] if starter_sig else None
    ok, err = _check_module_loads(code, expected_name)
    if not ok:
        return 1, [f"Module load/import error in sandbox: {err.strip() or 'Unknown error'}"]

    return 0, []


class SpecDecompositionHarness(AgenticHarness):
    """Decomposes problem specs into explicit functional requirements before coding."""

    MAX_CALLS = 3

    def _build_decomposition_prompt(
        self, instruction_prompt: str, libs: list[str]
    ) -> str:
        libs_line = f"Relevant libraries: {', '.join(libs)}\n\n" if libs else ""
        return (
            "Analyze the following Python programming problem and decompose it into "
            "explicit, concise functional requirements before writing any code.\n\n"
            f"Problem Specification:\n{instruction_prompt.strip()}\n\n"
            f"{libs_line}"
            "Produce a structured specification with these exact sections:\n"
            "1. Function Signature & Starter Context:\n"
            "   - Exact function name, parameter names, parameter order, and default values "
            "from the starter code (must be preserved verbatim).\n"
            "   - Starter imports and constants, and what they indicate about the intended approach.\n"
            "2. Input Types & Constraints:\n"
            "   - Expected type, unit, format, and valid range for each parameter based strictly "
            "on the specification and starter signature.\n"
            "3. Expected Return Types & Structures:\n"
            "   - Exact return type(s), tuple element order, container/DataFrame schemas, "
            "column/key names, and plot object details (labels, titles, styling) if applicable.\n"
            "4. Explicit Exception Handling Requirements:\n"
            "   - ONLY the exception types and trigger conditions explicitly required by the prompt.\n"
            "   - Explicitly note not to invent unrequested custom exceptions and not to swallow "
            "genuine errors on invalid inputs.\n"
            "5. Required Side Effects:\n"
            "   - Files/directories created or modified, naming conventions, plots, external "
            "processes, seeding, or resource cleanup required by the problem.\n"
            "6. Boundary Conditions:\n"
            "   - Empty inputs, zero or negative counts, single-element or degenerate data, "
            "missing directories, and how to handle them cleanly without inventing extra exceptions.\n\n"
            "Rules:\n"
            "- Derive every item strictly from the problem specification and starter code.\n"
            "- Do NOT invent requirements, exceptions, parameters, or behaviors not present in the problem.\n"
            "- Do NOT write the full implementation yet; output only the concise structured specification."
        )

    def _build_generation_prompt(
        self,
        instruction_prompt: str,
        spec_text: str,
        lib_docs: str,
    ) -> str:
        sections = [
            "Implement a complete, self-contained Python solution for the problem below "
            "using the structured functional specification.",
            f"Problem Specification:\n{instruction_prompt.strip()}",
        ]
        if spec_text.strip():
            sections.append(f"Structured Functional Requirements:\n{spec_text.strip()}")
        if lib_docs.strip():
            sections.append(
                f"Installed Library API Reference (use compatible signatures):\n{lib_docs.strip()}"
            )
        sections.append(
            "Implementation Guidelines:\n"
            "- Preserve the EXACT starter function signature (function name, parameter names, "
            "order, and default values), starter imports, and starter constants. If an import "
            "name collides with a parameter name, import the module or use an alias—NEVER rename a parameter.\n"
            "- Implement every requirement in the structured specification faithfully without "
            "inventing unrequested exceptions, extra parameters, or undocumented behaviors.\n"
            "- Prefer direct, compatible usage of the starter-imported libraries.\n"
            "- Handle boundary conditions cleanly without crashing or raising unrequested errors.\n"
            "- Do not include example calls, unit tests, or an `if __name__ == '__main__':` block.\n"
            "- Output ONLY one complete, self-contained ```python ... ``` code block."
        )
        return "\n\n".join(sections)

    def _build_repair_prompt(
        self,
        instruction_prompt: str,
        spec_text: str,
        previous_code: str,
        issues: list[str],
        lib_docs: str,
    ) -> str:
        issue_text = "\n".join(f"- {issue}" for issue in issues)
        sections = [
            "The generated Python solution failed objective verification checks. "
            "Make the minimal targeted fix needed to resolve these errors while preserving "
            "all correct behavior.",
            f"Verification Errors:\n{issue_text}",
            f"Problem Specification:\n{instruction_prompt.strip()}",
        ]
        if spec_text.strip():
            sections.append(f"Structured Functional Requirements:\n{spec_text.strip()}")
        if lib_docs.strip():
            sections.append(f"Installed Library API Reference:\n{lib_docs.strip()}")
        sections.append(f"Previous Solution:\n```python\n{previous_code}\n```")
        sections.append(
            "Return ONLY one complete, corrected, self-contained ```python ... ``` code block."
        )
        return "\n\n".join(sections)

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SpecDecompositionHarness",
        )

        libs = parse_libs_field(row.libs)
        starter_sig = _extract_starter_signature(row.instruction_prompt)
        expected_func_name = starter_sig["name"] if starter_sig else None

        try:
            raw_lib_docs = introspect_libs(row.libs, row.instruction_prompt) or ""
        except Exception:
            raw_lib_docs = ""
        lib_docs = _truncate_text(raw_lib_docs, max_chars=2500) if raw_lib_docs else ""

        calls_used = 0

        # Stage 1: Decompose problem specification into explicit functional requirements
        spec_prompt = self._build_decomposition_prompt(row.instruction_prompt, libs)
        spec_text = client.generate(
            spec_prompt, usage=trace.usage, max_output_tokens=2048
        )
        calls_used += 1

        # Stage 2: Generate solution strictly from the structured specification
        gen_prompt = self._build_generation_prompt(
            row.instruction_prompt, spec_text, lib_docs
        )
        raw_solution = client.generate(
            gen_prompt, usage=trace.usage, max_output_tokens=8192
        )
        calls_used += 1
        solution = _extract_solution(raw_solution, expected_func_name)

        # Stage 3: Objective static + module-load verification; repair ONLY on objective defect
        tier, issues = _evaluate_candidate(solution, starter_sig)
        if tier > 0:
            trace.error_history.extend(issues)
            if calls_used < self.MAX_CALLS:
                repair_prompt = self._build_repair_prompt(
                    row.instruction_prompt,
                    spec_text,
                    solution,
                    issues,
                    lib_docs,
                )
                raw_repaired = client.generate(
                    repair_prompt, usage=trace.usage, max_output_tokens=8192
                )
                calls_used += 1
                repaired = _extract_solution(raw_repaired, expected_func_name)
                repaired_tier, repaired_issues = _evaluate_candidate(
                    repaired, starter_sig
                )
                if repaired_tier > 0:
                    trace.error_history.extend(repaired_issues)
                if repaired and repaired_tier < tier:
                    solution = repaired

        trace.final_solution = solution
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace