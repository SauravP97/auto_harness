import re
import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
from auto_harness_with_tools import introspect_libs, parse_libs_field


def _check_syntax(code: str) -> tuple[bool, str]:
    if not code or not code.strip():
        return False, "Empty Python code extracted."
    try:
        compile(code, "<candidate>", "exec")
        return True, ""
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"


def _build_sandbox_script(solution: str, test_code: str, libs: list[str]) -> str:
    preamble = [
        "import os, tempfile, shutil, atexit",
        "_tmp_dir = tempfile.mkdtemp(prefix='meta_harness_')",
        "os.chdir(_tmp_dir)",
        "atexit.register(shutil.rmtree, _tmp_dir, True)",
    ]
    if any(lib in ("matplotlib", "seaborn") for lib in libs):
        preamble.extend(
            [
                "os.environ['MPLBACKEND'] = 'Agg'",
                "import matplotlib",
                "matplotlib.use('Agg')",
            ]
        )
    parts = ["\n".join(preamble), solution]
    if test_code.strip():
        parts.append(test_code)
    return "\n\n".join(parts) + "\n"


def _sanitize_tests(code: str) -> str:
    if not code or not code.strip():
        return ""
    cleaned = re.sub(
        r"unittest\.main\s*\([^)]*\)",
        "assert unittest.main(argv=['test'], exit=False).result.wasSuccessful(), 'unittest failed'",
        code,
    )
    ok, _ = _check_syntax(cleaned)
    if not ok or "assert" not in cleaned:
        return ""
    return cleaned


def _audit_contracts(solution: str, prompt: str, libs: list[str]) -> list[str]:
    issues: list[str] = []
    fn_match = re.search(r"def\s+(\w+)\s*\(", prompt)
    if fn_match:
        fn_name = fn_match.group(1)
        if not re.search(rf"def\s+{re.escape(fn_name)}\s*\(", solution):
            issues.append(f"Missing required function definition `{fn_name}`.")
    has_plot = any(lib in ("matplotlib", "seaborn") for lib in libs)
    if has_plot:
        if re.search(r"\blabel\s*=", solution) and not re.search(
            r"(?:\.|plt\.)legend\s*\(", solution
        ):
            issues.append(
                "Plot defines series `label=` but never calls `ax.legend()` / `plt.legend()`."
            )
        if re.search(r"plt\.close\s*\(", solution):
            issues.append("Do not call `plt.close()` on figures/axes being returned.")
    if "numpy" in libs and "pandas" in libs:
        if re.search(r"\.std\s*\(\s*\)", solution) and "np.std" not in solution:
            issues.append(
                "Both `numpy` and `pandas` are imported; Series/DataFrame `.std()` uses ddof=1 "
                "whereas `np.std()` uses ddof=0. Prefer `np.std` unless sample std is requested."
            )
    if "pandas" in libs and re.search(
        r"numeric_cols\s*\[\s*0\s*\]|df\.columns\s*\[\s*0\s*\]", solution
    ):
        issues.append(
            "Avoid silently falling back to an arbitrary column (`numeric_cols[0]`/`df.columns[0]`); "
            "match semantic column name variants and raise `KeyError` if absent."
        )
    if "requests" in libs and re.search(r"status_code\s*[!=]=\s*200", solution):
        issues.append(
            "Prefer `response.raise_for_status()` over `status_code != 200` for live and mocked responses."
        )
    if "socket" in libs and ".bind(" in solution:
        if "SO_REUSEADDR" not in solution or "finally:" not in solution:
            issues.append(
                "Socket servers must set `SO_REUSEADDR`, cap `select` timeout, and close sockets in `finally:`."
            )
    return issues


def _classify_error(output: str, contract_issues: list[str]) -> str:
    text = output or ""
    hints: list[str] = []
    if "Timeout" in text or "timed out" in text.lower():
        hints.append(
            "Execution timed out: cap `select`/loop timeouts, avoid blocking I/O, and close sockets in `finally:`."
        )
    if "AssertionError" in text:
        hints.append(
            "Assertion mismatch: verify exact return types, tuple order, dict nesting, ddof=0 vs 1, case preservation, plot titles/labels/legend, and native library behavior."
        )
    if "KeyError" in text or "AttributeError" in text:
        hints.append(
            "Key/Attribute error: check verified library signatures, DataFrame column resolution, and dict key structures."
        )
    if "ValueError" in text or "TypeError" in text:
        hints.append(
            "Value/Type error: check input element shapes (e.g., plain numbers vs `(label, value)` tuples), array reshaping, and required vs unrequested exceptions."
        )
    if contract_issues:
        hints.append(
            "Static contract audit flagged:\n- " + "\n- ".join(contract_issues)
        )
    return (
        "\n".join(hints)
        or "Diagnose the traceback carefully and align the solution with every task requirement."
    )


def _compact_error(output: str, max_chars: int = 1600) -> str:
    text = (output or "").strip()
    return text if len(text) <= max_chars else "...[truncated]...\n" + text[-max_chars:]


class SpecContractVerifyRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name=self.__class__.__name__,
        )
        libs = parse_libs_field(row.libs)
        api_docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
        api_section = (
            f"\nVerified installed library signatures:\n{api_docs[:2400]}\n"
            if api_docs
            else ""
        )
        calls = 0

        # Call 1: Generate spec-aligned solution
        draft_prompt = (
            "Write a complete, self-contained Python solution for the task below.\n"
            "Requirements:\n"
            "- Preserve the exact starter imports, constants, and function signature; keep code concise (no verbose docstrings).\n"
            "- Use the imported libraries natively: do NOT substitute synthetic zeros for native library edge-case outputs (e.g., `scipy.stats.zscore` returning NaN on constant/single-element arrays) and do NOT raise exceptions not requested in the prompt.\n"
            "- When both `numpy` and `pandas` are imported, prefer `np.mean`/`np.std` (ddof=0) unless sample std (ddof=1) is explicitly requested.\n"
            "- If a DataFrame column is implied by domain wording without an exact quoted name, match case-insensitive/snake_case semantic variants and raise `KeyError` if none exist (never fall back to an arbitrary column).\n"
            "- For case-insensitive text matching/replacement, use `re.IGNORECASE` while preserving original text casing unless lowercasing is explicitly requested.\n"
            "- If a numeric sequence parameter may contain `(label, number)` tuples or plain numbers, extract the numeric values cleanly.\n"
            "- When returning per-item results for multiple checks/metrics/predicates, map each item to a dict `{check: value}` rather than a positional list.\n"
            "- For matplotlib/seaborn plots: set exact requested titles and axis labels, call `ax.legend()` whenever series have `label=...`, call `plt.show()` before returning unless forbidden, never call `plt.close()` on returned objects, and return the exact requested objects.\n"
            "- For `requests`, use `response.raise_for_status()` instead of `status_code != 200`.\n"
            "- For socket servers, set `SO_REUSEADDR`, cap `select` timeout to `min(remaining, 0.1)`, and close all sockets in `finally:`.\n"
            "- Return ONLY one ```python ... ``` block.\n"
            f"{api_section}\nTask:\n{row.instruction_prompt}\n"
        )
        solution = extract_python_code(
            client.generate(draft_prompt, usage=trace.usage, max_output_tokens=4096)
        )
        calls += 1
        syn_ok, syn_err = _check_syntax(solution)

        # If Call 1 had a syntax error, repair syntax first before generating tests
        if not syn_ok and calls < 4:
            fix_prompt = (
                f"Fix the Python syntax error below and return ONLY one complete ```python ... ``` block.\n"
                f"Error: {syn_err}\n\nTask:\n{row.instruction_prompt}\n\nBroken code:\n```python\n{solution}\n```\n"
            )
            repaired = extract_python_code(
                client.generate(fix_prompt, usage=trace.usage, max_output_tokens=4096)
            )
            calls += 1
            rep_ok, rep_err = _check_syntax(repaired)
            if rep_ok:
                solution, syn_ok, syn_err = repaired, True, ""

        test_code = ""
        tests_ok = False
        failure_output = syn_err
        contract_issues = (
            _audit_contracts(solution, row.instruction_prompt, libs) if syn_ok else []
        )

        # Call 2 (or 3): Spec-first independent self-test generation (does NOT see candidate solution)
        if syn_ok and calls < 4:
            test_prompt = (
                "Write a concise Python verification script (<= 60 lines) derived STRICTLY from the task specification.\n"
                "Rules:\n"
                "- Assume the target function and starter constants are already defined in the same namespace; do NOT redefine or import them.\n"
                "- Use plain `assert` statements (NEVER `unittest.main()` or `sys.exit()`).\n"
                "- Assert exact return types, tuple lengths, dict key structures, DataFrame columns/values, and native library behavior (e.g., `np.std` ddof=0 when numpy is imported, NaN from `zscore` on constant inputs).\n"
                "- For plots: assert exact title, axis labels, non-empty lines/bars/patches, and `ax.get_legend() is not None` when multiple series are plotted.\n"
                "- Test edge cases (mixed-case text, boundary/minimal inputs) and every explicitly specified exception.\n"
                "- Create temporary files in the current working directory; mock external HTTP calls with `unittest.mock`; use short timeouts (<= 0.5s) and ephemeral ports for servers so tests finish in < 3s.\n"
                "- Return ONLY one ```python ... ``` block.\n"
                f"{api_section[:1400]}\nTask:\n{row.instruction_prompt}\n"
            )
            raw_tests = client.generate(
                test_prompt, usage=trace.usage, max_output_tokens=2048
            )
            calls += 1
            test_code = _sanitize_tests(extract_python_code(raw_tests))
            tests_ok, out = run_python_sandbox(
                _build_sandbox_script(solution, test_code, libs), timeout_sec=10
            )
            failure_output = (
                "" if tests_ok else (out or "Sandbox execution failed without output.")
            )

        best_solution = solution
        best_score = (int(syn_ok and tests_ok), int(syn_ok), -len(contract_issues))

        # Calls 3-4: Error-specific diagnosis & verified repair loop
        while calls < 4 and (not syn_ok or not tests_ok or contract_issues):
            err_tail = _compact_error(failure_output)
            guidance = _classify_error(err_tail, contract_issues)
            repair_prompt = (
                "Diagnose and fix the candidate Python solution below.\n"
                f"Targeted guidance:\n{guidance}\n\n"
                "Instructions:\n"
                "- Fix all real bugs in the solution (API mismatches, return types/structures, ddof/normalization semantics, casing, plot titles/labels/legend, exceptions, or resource cleanup).\n"
                "- If a test assertion contradicts the task specification, keep the solution strictly compliant with the task specification.\n"
                "- Return ONLY one ```python ... ``` block with the complete corrected solution (no test code).\n"
                f"{api_section[:1600]}\nTask:\n{row.instruction_prompt}\n\n"
                f"Current solution:\n```python\n{solution}\n```\n\n"
                + (
                    f"Independent spec tests:\n```python\n{test_code}\n```\n\n"
                    if test_code
                    else ""
                )
                + (
                    f"Sandbox traceback / output:\n```\n{err_tail}\n```\n"
                    if err_tail
                    else ""
                )
            )
            repaired = extract_python_code(
                client.generate(
                    repair_prompt, usage=trace.usage, max_output_tokens=4096
                )
            )
            calls += 1
            rep_syn_ok, rep_syn_err = _check_syntax(repaired)
            if not rep_syn_ok:
                failure_output = rep_syn_err
                continue

            rep_issues = _audit_contracts(repaired, row.instruction_prompt, libs)
            rep_tests_ok, rep_out = run_python_sandbox(
                _build_sandbox_script(repaired, test_code, libs), timeout_sec=10
            )
            rep_smoke_ok = (
                rep_tests_ok
                or run_python_sandbox(
                    _build_sandbox_script(repaired, "", libs), timeout_sec=10
                )[0]
            )
            rep_score = (int(rep_tests_ok), int(rep_smoke_ok), -len(rep_issues))

            if rep_score >= best_score:
                best_solution = repaired
                best_score = rep_score

            solution, syn_ok, tests_ok, contract_issues = (
                repaired,
                True,
                rep_tests_ok,
                rep_issues,
            )
            failure_output = (
                ""
                if rep_tests_ok
                else (rep_out or "Sandbox execution failed without output.")
            )

        trace.final_solution = best_solution
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
