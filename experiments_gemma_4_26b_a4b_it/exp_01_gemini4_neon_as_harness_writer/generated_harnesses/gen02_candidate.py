import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_PREAMBLE = "import os\nos.environ.setdefault('MPLBACKEND', 'Agg')\n"


def _extract_signatures(code: str) -> str:
    sigs = re.findall(r"(?m)^(?:def|class)\s+\w+.*:$", code)
    return "\n".join(sigs[:10])


def _diagnose_error(output: str, code: str) -> str:
    hints: list[str] = []
    if re.search(r"timeout|timed out", output, re.I):
        hints.append(
            "Timed out: remove blocking calls (e.g. plt.show()), slow network I/O, or infinite loops."
        )
    if "AttributeError" in output:
        hints.append(
            "AttributeError: verify object types, tuple unpacking order (e.g. pub, priv = rsa.newkeys(...)), and installed APIs."
        )
    if any(k in output for k in ("ValueError", "TypeError", "KeyError")):
        hints.append(
            "API/data mismatch: check installed library signatures, pandas/statsmodels freq/period params, dtypes, and validation."
        )
    if "AssertionError" in output:
        hints.append(
            "Contract/behavior test failed: re-check exact spec for dtypes (int vs float), RNG (random vs numpy.random), column names, ordering, and math/trend invariants."
        )
    if any(k in output for k in ("ImportError", "ModuleNotFoundError")):
        hints.append(
            "Import error: use only stdlib and the task's installed libraries."
        )
    if any(k in output for k in ("SyntaxError", "IndentationError")):
        hints.append("Syntax error: ensure clean, complete, valid Python.")
    if re.search(r"(?m)^\s*plt\.show\s*\(", code):
        hints.append("Remove plt.show() so headless execution never hangs.")
    return (
        " ".join(hints)
        or "Inspect the traceback carefully and fix the root cause in the solution."
    )


class ContractVerifiedHarness(AgenticHarness):
    def _eval_candidate(self, solution: str, tests: str) -> tuple[int, str]:
        if not solution.strip():
            return 0, "Empty solution extracted."
        ok_sol, out_sol = run_python_sandbox(_PREAMBLE + solution, timeout_sec=8)
        if not ok_sol:
            return 0, out_sol
        if not tests.strip():
            return 2, ""
        ok_test, out_test = run_python_sandbox(
            f"{_PREAMBLE}{solution}\n\n{tests}", timeout_sec=10
        )
        return (2, "") if ok_test else (1, out_test)

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="ContractVerifiedHarness",
        )
        libs = parse_libs_field(row.libs)
        try:
            lib_docs = (introspect_libs(row.libs, row.instruction_prompt) or "")[:4000]
        except Exception:
            lib_docs = ""
        docs_block = (
            f"\n=== INSTALLED LIBRARY API DOCS ===\n{lib_docs}\n" if lib_docs else ""
        )
        calls = 0

        # Call 1: Spec- & API-grounded solution generation
        sol_prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Requirements:\n"
            "- Match the exact function name, parameters, defaults, return types, dtypes, column names, and exceptions.\n"
            "- Follow the installed library APIs below (check argument names, freq/period aliases, and tuple unpacking orders).\n"
            "- Use the exact RNG library/seed behavior requested; never call plt.show(); avoid slow or blocking operations.\n"
            "- Do NOT include example/test code outside the required definitions. Return ONLY one ```python ... ``` block.\n\n"
            f"Libraries: {libs}{docs_block}\n=== TASK ===\n{row.instruction_prompt}\n"
        )
        calls += 1
        solution = extract_python_code(client.generate(sol_prompt, usage=trace.usage))

        # Call 2: Spec-driven contract, edge-case & behavioral self-tests (no solution body to avoid confirmation bias)
        sigs = _extract_signatures(solution)
        sig_note = f"\nTarget definitions already in scope:\n{sigs}\n" if sigs else ""
        test_prompt = (
            "Write a concise, fast (<3s) standalone Python test script using `assert` to strictly verify a solution to the task below.\n"
            "Rules:\n"
            "- Assume the target function(s) are ALREADY defined in global scope; do NOT redefine them.\n"
            "- Import any libraries your tests need; use tempfile.TemporaryDirectory() for all file paths; never call plt.show().\n"
            "- Test ALL of: (1) exact return type, tuple element types, DataFrame columns/dtypes/index, Axes/Figure types; "
            "(2) spec details like int vs float, seed determinism, formatting, and value ranges; "
            "(3) semantic/behavioral invariants (e.g., trend direction on increasing/decreasing inputs, decrypt/decode round-trips, input sensitivity); "
            "(4) edge cases and every exception type specified in the prompt.\n"
            "- Avoid brittle assertions on unspecified exact random numbers. Return ONLY one ```python ... ``` block.\n\n"
            f"Libraries: {libs}{sig_note}{docs_block}\n=== TASK ===\n{row.instruction_prompt}\n"
        )
        calls += 1
        tests = extract_python_code(client.generate(test_prompt, usage=trace.usage))
        try:
            compile(tests, "<self_tests>", "exec")
        except SyntaxError:
            tests = ""

        score, err_out = self._eval_candidate(solution, tests)
        best_solution, best_score = solution, score

        # Calls 3-4: Error-specific diagnostic repair loop
        while best_score < 2 and calls < 4:
            diagnosis = _diagnose_error(err_out, solution)
            repair_prompt = (
                "The Python solution failed verification. Fix the root cause in the solution.\n"
                f"Diagnosis: {diagnosis}\n"
                "Strictly adhere to the task specification (do NOT hardcode test inputs). "
                "Return ONLY one complete, self-contained ```python ... ``` block for the fixed solution.\n\n"
                f"Libraries: {libs}{docs_block}\n=== TASK ===\n{row.instruction_prompt}\n\n"
                f"=== CURRENT SOLUTION ===\n```python\n{solution}\n```\n\n"
                f"=== SELF-TESTS ===\n```python\n{tests}\n```\n\n"
                f"=== SANDBOX OUTPUT ===\n{err_out[-2500:]}\n"
            )
            calls += 1
            candidate = extract_python_code(
                client.generate(repair_prompt, usage=trace.usage)
            )
            if not candidate.strip():
                break
            solution = candidate
            score, err_out = self._eval_candidate(solution, tests)
            if score >= best_score:
                best_solution, best_score = solution, score

        trace.final_solution = best_solution
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
