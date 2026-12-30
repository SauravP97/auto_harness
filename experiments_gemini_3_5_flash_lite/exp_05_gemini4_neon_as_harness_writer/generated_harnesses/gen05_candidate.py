import ast
import re
import time

from auto_harness_with_tools import parse_libs_field
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class GenerateCritiqueRefineHarness(AgenticHarness):
    """Generate-critique-refine harness with strict preservation of valid initial solutions."""

    MAX_CALLS = 4

    @staticmethod
    def _clean_instruction(instruction: str) -> str:
        text = instruction.strip()
        if text.endswith("``") and not text.endswith("```"):
            text += "`"
        return text

    @staticmethod
    def _extract_starter_code(instruction: str) -> str:
        marker = "You should write self-contained code starting with:"
        idx = instruction.rfind(marker)
        search_region = instruction[idx + len(marker) :] if idx != -1 else instruction
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", search_region, flags=re.DOTALL)
        if blocks:
            return blocks[-1].strip()
        if idx != -1:
            return search_region.strip().strip("`").strip()
        return ""

    @classmethod
    def _extract_expected_signature(cls, instruction: str) -> dict | None:
        starter = cls._extract_starter_code(instruction)
        if not starter:
            return None
        lines = starter.splitlines()
        for i, line in enumerate(lines):
            if not re.match(r"^(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(", line):
                continue
            buf: list[str] = []
            for j in range(i, min(len(lines), i + 20)):
                buf.append(lines[j])
                candidate = "\n".join(buf)
                if not candidate.rstrip().endswith(":"):
                    continue
                try:
                    mod = ast.parse(candidate + "\n    pass\n")
                except SyntaxError:
                    continue
                if mod.body and isinstance(mod.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn = mod.body[0]
                    return {
                        "name": fn.name,
                        "is_async": isinstance(fn, ast.AsyncFunctionDef),
                        "pos_args": [a.arg for a in fn.args.posonlyargs + fn.args.args],
                        "kwonly_args": [a.arg for a in fn.args.kwonlyargs],
                        "has_vararg": fn.args.vararg is not None,
                        "has_kwarg": fn.args.kwarg is not None,
                    }
        return None

    @staticmethod
    def _is_valid_syntax(code: str) -> bool:
        if not code or not code.strip():
            return False
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    @staticmethod
    def _is_stub_body(body: list[ast.stmt]) -> bool:
        for stmt in body:
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                if isinstance(stmt.value.value, str) or stmt.value.value is Ellipsis:
                    continue
            if isinstance(stmt, ast.Raise):
                exc = stmt.exc
                if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                    continue
                if (
                    isinstance(exc, ast.Call)
                    and isinstance(exc.func, ast.Name)
                    and exc.func.id == "NotImplementedError"
                ):
                    continue
            return False
        return True

    def _select_code(self, raw: str, expected_func_name: str | None) -> str:
        primary = extract_python_code(raw)
        func_pat = (
            rf"\bdef\s+{re.escape(expected_func_name)}\s*\("
            if expected_func_name
            else None
        )
        if primary and self._is_valid_syntax(primary):
            if not func_pat or re.search(func_pat, primary):
                return primary

        blocks = [
            b.strip()
            for b in re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL)
            if b.strip()
        ]
        if func_pat:
            for block in reversed(blocks):
                if re.search(func_pat, block) and self._is_valid_syntax(block):
                    return block
        for block in reversed(blocks):
            if self._is_valid_syntax(block):
                return block
        return primary or raw.strip()

    def _validate_code(self, code: str, expected_sig: dict | None) -> list[str]:
        if not code or not code.strip():
            return ["Empty Python solution generated."]
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

        errors: list[str] = []
        if expected_sig is not None:
            top_funcs = {
                node.name: node
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            fname = expected_sig["name"]
            fn = top_funcs.get(fname)
            if fn is None:
                errors.append(f"Missing required top-level function '{fname}'.")
            else:
                if isinstance(fn, ast.AsyncFunctionDef) != expected_sig["is_async"]:
                    kind = "async def" if expected_sig["is_async"] else "def"
                    errors.append(f"Function '{fname}' must be declared with '{kind}'.")
                got_pos = [a.arg for a in fn.args.posonlyargs + fn.args.args]
                if got_pos != expected_sig["pos_args"]:
                    errors.append(
                        f"Function '{fname}' parameter mismatch: "
                        f"expected {expected_sig['pos_args']}, got {got_pos}."
                    )
                got_kw = [a.arg for a in fn.args.kwonlyargs]
                if got_kw != expected_sig["kwonly_args"]:
                    errors.append(
                        f"Function '{fname}' keyword-only parameter mismatch: "
                        f"expected {expected_sig['kwonly_args']}, got {got_kw}."
                    )
                if (fn.args.vararg is not None) != expected_sig["has_vararg"]:
                    errors.append(f"Function '{fname}' *args signature mismatch.")
                if (fn.args.kwarg is not None) != expected_sig["has_kwarg"]:
                    errors.append(f"Function '{fname}' **kwargs signature mismatch.")
                if self._is_stub_body(fn.body):
                    errors.append(f"Function '{fname}' body is unimplemented.")

        if errors:
            return errors

        # Verify top-level imports and definitions load cleanly without triggering __main__ blocks.
        probe = (
            f"_src = {code!r}\n"
            "exec(compile(_src, '<solution>', 'exec'), {'__name__': 'solution'})\n"
        )
        ok, err = run_python_sandbox(probe, timeout_sec=10)
        if not ok and "timeout" not in err.lower() and "timed out" not in err.lower():
            errors.append(f"Module import/definition error: {err.strip()}")
        return errors

    @staticmethod
    def _build_generate_prompt(instruction: str) -> str:
        return (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{instruction}\n"
        )

    @staticmethod
    def _build_critique_prompt(
        instruction: str,
        solution: str,
        libs: list[str],
        static_errors: list[str],
    ) -> str:
        libs_line = f"Listed libraries: {', '.join(libs)}\n\n" if libs else ""
        static_block = ""
        if static_errors:
            formatted = "\n".join(f"- {e}" for e in static_errors)
            static_block = (
                "Automated syntax/import validation already detected these errors:\n"
                f"{formatted}\n\n"
            )
        return (
            "You are an independent correctness reviewer auditing a Python solution "
            "strictly against its original specification.\n\n"
            "Report ONLY concrete, definite correctness violations:\n"
            "1. Direct contradiction of the specification, starter code (function signature, "
            "defaults, provided constants), or any inline example/doctest.\n"
            "2. Wrong return type, tuple ordering, required keys/column names/dtypes, or "
            "required literal strings/titles/labels.\n"
            "3. Definite runtime crash or logic bug on valid/boundary inputs implied by the "
            "specification (e.g., mismatched collection lengths when constructing structured "
            "outputs, invalid scalar-vs-sequence handling, unguarded empty-input crash, wrong "
            "encoding/transformation, silently dropping keys/items required in the output, or "
            "overly strict parsing when the input format is not restricted by the specification).\n"
            "4. Missing an explicitly required exception or side effect, OR inventing an "
            "unrequested exception or extra restrictive check that rejects valid inputs.\n\n"
            "Do NOT report:\n"
            "- Style, formatting, naming, comments, docstrings, or readability preferences.\n"
            "- Speculative requirements or extra validations not stated in the specification.\n"
            "- Reasonable choices where the specification is intentionally open.\n\n"
            "Default to VERDICT: PASS unless you find at least one indisputable correctness bug.\n"
            "Do NOT write replacement code.\n\n"
            "Required output format:\n"
            "- If no concrete violation exists, output ONLY:\n"
            "VERDICT: PASS\n"
            "- If concrete violations exist, output:\n"
            "VERDICT: FAIL\n"
            "VIOLATIONS:\n"
            "1. <Specific code defect and exact specification requirement or runtime bug violated>\n\n"
            f"{libs_line}"
            f"{static_block}"
            f"=== ORIGINAL SPECIFICATION ===\n{instruction}\n\n"
            f"=== CANDIDATE SOLUTION ===\n```python\n{solution}\n```\n"
        )

    @staticmethod
    def _parse_review(raw_review: str) -> tuple[bool, str]:
        if not raw_review or not raw_review.strip():
            return True, ""

        text = raw_review.strip()
        m = re.search(
            r"\bVERDICT\b\s*[:\-]?\s*[*_`]*\b(PASS|FAIL)\b",
            text,
            flags=re.IGNORECASE,
        )
        if not m:
            # Ambiguous review without explicit FAIL verdict -> preserve original solution.
            return True, ""

        verdict = m.group(1).upper()
        if verdict == "PASS":
            return True, ""

        remainder = text[m.end() :].strip()
        v_match = re.search(r"\bVIOLATIONS\b\s*[:\-]?\s*", remainder, flags=re.IGNORECASE)
        violations = remainder[v_match.end() :].strip() if v_match else remainder

        if not violations:
            return True, ""
        if re.fullmatch(
            r"(?:[-*•\s]*)(?:none|n/a|no\s+(?:concrete\s+)?violations?(?:\s+found)?)[.\s]*",
            violations,
            flags=re.IGNORECASE,
        ):
            return True, ""
        return False, violations

    @staticmethod
    def _build_refine_prompt(
        instruction: str,
        initial_solution: str,
        violations: str,
    ) -> str:
        return (
            "Refine the Python solution below to fix ONLY the concrete correctness violations listed.\n"
            "Rules:\n"
            "- Preserve all working parts of the original solution, including exact function signature, "
            "defaults, starter constants, and imports.\n"
            "- Make minimal, targeted fixes for the listed violations only; do NOT rewrite for style "
            "or add unrequested behavior/exceptions.\n"
            "- Return ONLY one complete, self-contained ```python ... ``` block.\n\n"
            f"=== ORIGINAL SPECIFICATION ===\n{instruction}\n\n"
            f"=== INITIAL SOLUTION ===\n```python\n{initial_solution}\n```\n\n"
            f"=== CONCRETE VIOLATIONS TO FIX ===\n{violations}\n"
        )

    @staticmethod
    def _build_error_repair_prompt(
        instruction: str,
        code: str,
        errors: list[str],
    ) -> str:
        err_block = "\n".join(f"- {e}" for e in errors)
        return (
            "The Python solution below failed syntax, signature, or module-import validation.\n"
            "Fix ONLY these validation errors while preserving the solution's logic.\n"
            "Return ONLY one complete, self-contained ```python ... ``` block.\n\n"
            f"=== ORIGINAL SPECIFICATION ===\n{instruction}\n\n"
            f"=== SOLUTION ===\n```python\n{code}\n```\n\n"
            f"=== VALIDATION ERRORS ===\n{err_block}\n"
        )

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="GenerateCritiqueRefineHarness",
        )
        instruction = self._clean_instruction(row.instruction_prompt)
        libs = parse_libs_field(row.libs) or []
        expected_sig = self._extract_expected_signature(instruction)
        expected_func_name = expected_sig["name"] if expected_sig else None

        calls = 0

        # Call 1: Generate initial solution.
        gen_prompt = self._build_generate_prompt(instruction)
        raw_initial = client.generate(gen_prompt, usage=trace.usage)
        calls += 1
        initial_code = self._select_code(raw_initial, expected_func_name)

        # Lightweight static + module-load verification of initial solution.
        initial_errors = self._validate_code(initial_code, expected_sig)
        if initial_errors:
            trace.error_history.extend(initial_errors)

        # Call 2: Independent review against the original specification.
        critique_prompt = self._build_critique_prompt(
            instruction, initial_code, libs, initial_errors
        )
        raw_review = client.generate(
            critique_prompt, usage=trace.usage, max_output_tokens=768
        )
        calls += 1
        review_passed, review_violations = self._parse_review(raw_review)

        # Preserve the original solution if no concrete violation was identified.
        if not initial_errors and review_passed:
            trace.final_solution = initial_code
            trace.turns_used = calls
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        # Combine detected violations for targeted refinement.
        violation_parts: list[str] = []
        if initial_errors:
            violation_parts.append(
                "Validation errors:\n" + "\n".join(f"- {e}" for e in initial_errors)
            )
        if not review_passed and review_violations:
            trace.error_history.append(
                f"Reviewer violations: {review_violations[:500]}"
            )
            violation_parts.append(review_violations)
        combined_violations = "\n\n".join(violation_parts)

        # Call 3: Targeted refinement addressing only the concrete violations.
        final_code = initial_code
        if calls < self.MAX_CALLS and combined_violations:
            refine_prompt = self._build_refine_prompt(
                instruction, initial_code, combined_violations
            )
            raw_refined = client.generate(refine_prompt, usage=trace.usage)
            calls += 1
            if raw_refined and raw_refined.strip():
                refined_code = self._select_code(raw_refined, expected_func_name)
                refined_errors = self._validate_code(refined_code, expected_sig)
                if not refined_errors:
                    final_code = refined_code
                else:
                    trace.error_history.extend(refined_errors)
                    # Call 4 (rare fallback): Repair syntax/import error introduced during refinement.
                    repaired_code = ""
                    repaired_errors: list[str] = refined_errors
                    if calls < self.MAX_CALLS:
                        repair_prompt = self._build_error_repair_prompt(
                            instruction, refined_code, refined_errors
                        )
                        raw_repaired = client.generate(repair_prompt, usage=trace.usage)
                        calls += 1
                        if raw_repaired and raw_repaired.strip():
                            repaired_code = self._select_code(
                                raw_repaired, expected_func_name
                            )
                            repaired_errors = self._validate_code(
                                repaired_code, expected_sig
                            )
                            if repaired_errors:
                                trace.error_history.extend(repaired_errors)

                    if repaired_code and not repaired_errors:
                        final_code = repaired_code
                    elif not initial_errors:
                        # Never replace a valid initial solution with one failing validation.
                        final_code = initial_code
                    elif repaired_code and self._is_valid_syntax(repaired_code):
                        final_code = repaired_code
                    elif self._is_valid_syntax(refined_code) and not self._is_valid_syntax(
                        initial_code
                    ):
                        final_code = refined_code

        trace.final_solution = final_code
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace