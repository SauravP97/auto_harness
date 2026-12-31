import ast
import re
import sys
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = max_chars
    return text[:cut] + "\n... (truncated)"


def _is_valid_python(code: str) -> bool:
    if not code or not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _extract_expected_func_name(instruction_prompt: str) -> str:
    matches = re.findall(
        r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(",
        instruction_prompt,
        flags=re.MULTILINE,
    )
    return matches[-1] if matches else ""


def _defines_symbol(code: str, symbol: str) -> bool:
    if not symbol:
        return True
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == symbol:
                return True
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == symbol:
                    return True
    return False


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if (
        not isinstance(test, ast.Compare)
        or len(test.ops) != 1
        or len(test.comparators) != 1
        or not isinstance(test.ops[0], ast.Eq)
    ):
        return False
    left, right = test.left, test.comparators[0]

    def _is_name_dunder(n: ast.AST) -> bool:
        return isinstance(n, ast.Name) and n.id == "__name__"

    def _is_main_str(n: ast.AST) -> bool:
        return isinstance(n, ast.Constant) and n.value == "__main__"

    return (_is_name_dunder(left) and _is_main_str(right)) or (
        _is_main_str(left) and _is_name_dunder(right)
    )


def _build_standalone_script(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    lines = code.splitlines()
    future_lines: list[str] = []
    blank_ranges: list[tuple[int, int]] = []

    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            start = node.lineno - 1
            end = getattr(node, "end_lineno", node.lineno)
            future_lines.append("\n".join(lines[start:end]))
            blank_ranges.append((start, end))
        elif _is_main_guard(node):
            start = node.lineno - 1
            end = getattr(node, "end_lineno", node.lineno)
            blank_ranges.append((start, end))

    for start, end in blank_ranges:
        for idx in range(start, min(end, len(lines))):
            lines[idx] = ""

    parts: list[str] = []
    if future_lines:
        parts.append("\n".join(dict.fromkeys(future_lines)))
    parts.append('import os as _h_os\n_h_os.environ.setdefault("MPLBACKEND", "Agg")\n')
    parts.append("\n".join(lines))
    return "\n".join(parts)


def _parse_critique_verdict(critique_text: str) -> str:
    if not critique_text or not critique_text.strip():
        return "PASS"
    lines = [line.strip() for line in critique_text.splitlines() if line.strip()]
    for line in lines[:8]:
        cleaned = line.replace("*", "").replace("#", "").strip()
        match = re.search(r"VERDICT\s*:\s*(PASS|REVISE)\b", cleaned, flags=re.IGNORECASE)
        if match:
            verdict = match.group(1).upper()
            if verdict == "REVISE":
                # Require substantive defect notes beyond the verdict line
                remainder = "\n".join(lines[1:]).strip()
                return "REVISE" if len(remainder) >= 20 else "PASS"
            return "PASS"
    return "PASS"


class SpecAuditCritiqueHarness(AgenticHarness):
    """Selective API-informed drafting with independent specification-audit critique and surgical revision."""

    MAX_CALLS = 4

    def _get_selective_api_docs(self, row: DataSetRow) -> str:
        libs = parse_libs_field(row.libs)
        if not libs:
            return ""
        stdlib = getattr(sys, "stdlib_module_names", set())
        has_third_party = any(lib.split(".")[0] not in stdlib for lib in libs)
        if not has_third_party:
            return ""
        try:
            docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
            return _truncate_text(docs, 2200) if docs else ""
        except Exception:
            return ""

    def _draft_prompt(self, instruction_prompt: str, api_docs: str) -> str:
        api_section = ""
        if api_docs:
            api_section = (
                "\nInstalled library API reference (ensure compatibility with these signatures):\n"
                f"{api_docs}\n"
            )
        return (
            "Write a complete, self-contained Python solution (with all required imports) for the task below.\n"
            "Guidelines:\n"
            "- Follow the starter imports, constants, and function signature faithfully.\n"
            "- Implement every explicit requirement, edge case, return type, and doctest in the specification.\n"
            "- Keep the implementation direct and avoid adding unrequested behavior, extra output rows/columns, "
            "or undocumented checks on external/mockable objects.\n"
            "Return ONLY one ```python ... ``` block.\n"
            f"{api_section}\n"
            f"{instruction_prompt}\n"
        )

    def _standalone_repair_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        error_text: str,
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        return (
            "The Python solution below failed syntax, symbol, or import verification in the execution environment.\n"
            "Fix the error while staying faithful to the task specification.\n"
            "Return ONLY one complete ```python ... ``` block.\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Verification Error:\n```\n{_truncate_text(error_text, 1800)}\n```\n"
        )

    def _critique_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        return (
            "You are an independent, skeptical code reviewer auditing a candidate Python solution "
            "strictly against the task specification below.\n"
            "Perform this structured audit:\n"
            "1. Literal Specification & Doctest Check: Verify every explicit requirement—filtering rules, "
            "exact return types/shapes, exact column/key/title/label names, specified exceptions, and any doctest examples.\n"
            "2. Starter-Code Alignment: Check that all starter imports, constants, and parameters are preserved and "
            "used appropriately (an ignored starter import often signals a missed requirement or wrong approach).\n"
            "3. Concrete Mental Execution: Trace 2-3 concrete inputs line-by-line (normal/doctest input, boundary/empty "
            "input, and any alternative input format mentioned in the prompt such as URL vs local/file:// path or "
            "varying data shapes) to catch data-shaping, parsing, or runtime crashes.\n"
            "4. Unrequested Behavior & Mock Fragility: Flag unrequested extra output (e.g., blank rows/lines), "
            "unnecessary wrappers or undocumented attribute/method calls on external objects (like HTTP/file responses) "
            "that are not required by the spec, or overly narrow format/tokenization assumptions.\n"
            "5. Installed API Compatibility: If API docs are provided, check argument names and behavior.\n\n"
            "Decision rule (BE CONSERVATIVE to preserve working solutions):\n"
            "- If you find NO concrete, specification-grounded functional bug, respond with:\n"
            "  VERDICT: PASS\n"
            "  followed by one brief sentence.\n"
            "- ONLY if you identify one or more concrete bugs or clear specification violations, respond with:\n"
            "  VERDICT: REVISE\n"
            "  followed by a concise numbered list of concrete defects (what fails, on what concrete input, and the "
            "minimal fix). Do NOT include stylistic nitpicks, speculative requirements not in the prompt, or full code.\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Candidate Solution:\n```python\n{solution_code}\n```\n"
        )

    def _revision_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        critique_text: str,
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        return (
            "Apply minimal, targeted fixes to the Python solution below based on the independent specification audit.\n"
            "Rules:\n"
            "- Fix ONLY the concrete defects identified in the audit that are genuinely supported by the task specification.\n"
            "- Preserve all already-correct logic, exact starter imports, constants, and function signature.\n"
            "- Do NOT introduce unrequested features, extra output, or undocumented validation.\n"
            "Return ONLY one complete ```python ... ``` block.\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Specification Audit Findings:\n{_truncate_text(critique_text, 2400)}\n"
        )

    def _check_standalone(self, code: str, expected_func: str) -> tuple[bool, str]:
        if not _is_valid_python(code):
            return False, "SyntaxError: generated code is empty or not valid Python."
        if expected_func and not _defines_symbol(code, expected_func):
            return False, f"Missing expected top-level definition '{expected_func}'."
        script = _build_standalone_script(code)
        return run_python_sandbox(script, timeout_sec=10)

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SpecAuditCritiqueHarness",
        )
        expected_func = _extract_expected_func_name(row.instruction_prompt)
        api_docs = self._get_selective_api_docs(row)
        calls_used = 0

        # Call 1: Initial solution draft
        raw_draft = client.generate(
            self._draft_prompt(row.instruction_prompt, api_docs),
            usage=trace.usage,
        )
        calls_used += 1
        best_sol = extract_python_code(raw_draft)
        best_ok, draft_err = self._check_standalone(best_sol, expected_func)

        # Repair immediately if initial draft fails standalone syntax/symbol/import check
        if not best_ok:
            trace.error_history.append(f"[call1_standalone] {draft_err[:500]}")
            if calls_used < self.MAX_CALLS:
                raw_fix = client.generate(
                    self._standalone_repair_prompt(
                        row.instruction_prompt, api_docs, best_sol, draft_err
                    ),
                    usage=trace.usage,
                )
                calls_used += 1
                cand = extract_python_code(raw_fix)
                cand_ok, cand_err = self._check_standalone(cand, expected_func)
                if cand_ok:
                    best_sol = cand
                    best_ok = True
                else:
                    trace.error_history.append(f"[call{calls_used}_standalone] {cand_err[:500]}")
                    if _is_valid_python(cand) and not _is_valid_python(best_sol):
                        best_sol = cand

        # Independent specification-audit critique (only when budget remains for both critique and revision)
        if best_ok and calls_used <= self.MAX_CALLS - 2:
            raw_critique = client.generate(
                self._critique_prompt(row.instruction_prompt, api_docs, best_sol),
                usage=trace.usage,
            )
            calls_used += 1
            verdict = _parse_critique_verdict(raw_critique)

            if verdict == "REVISE" and calls_used < self.MAX_CALLS:
                raw_rev = client.generate(
                    self._revision_prompt(
                        row.instruction_prompt, api_docs, best_sol, raw_critique
                    ),
                    usage=trace.usage,
                )
                calls_used += 1
                rev_sol = extract_python_code(raw_rev)
                rev_ok, rev_err = self._check_standalone(rev_sol, expected_func)

                if rev_ok:
                    best_sol = rev_sol
                else:
                    trace.error_history.append(f"[call{calls_used}_rev_standalone] {rev_err[:500]}")
                    if calls_used < self.MAX_CALLS and _is_valid_python(rev_sol):
                        raw_fix2 = client.generate(
                            self._standalone_repair_prompt(
                                row.instruction_prompt, api_docs, rev_sol, rev_err
                            ),
                            usage=trace.usage,
                        )
                        calls_used += 1
                        fix_sol = extract_python_code(raw_fix2)
                        fix_ok, fix_err = self._check_standalone(fix_sol, expected_func)
                        if fix_ok:
                            best_sol = fix_sol
                        else:
                            trace.error_history.append(
                                f"[call{calls_used}_fix_standalone] {fix_err[:500]}"
                            )

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace