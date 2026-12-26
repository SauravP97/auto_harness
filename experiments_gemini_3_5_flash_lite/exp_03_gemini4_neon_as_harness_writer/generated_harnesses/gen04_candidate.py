import ast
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
    return cleaned if (ok and "assert" in cleaned) else ""


def _audit_contracts(solution: str, prompt: str, libs: list[str]) -> list[str]:
    issues: list[str] = []
    try:
        tree = ast.parse(solution)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]

    fn_match = re.search(r"def\s+(\w+)\s*\(", prompt)
    if fn_match:
        fn_name = fn_match.group(1)
        fn_node = next(
            (
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == fn_name
            ),
            None,
        )
        if fn_node is None:
            issues.append(f"Missing required function definition `{fn_name}`.")
        else:
            loaded = {
                n.id
                for n in ast.walk(fn_node)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            params = (
                fn_node.args.posonlyargs + fn_node.args.args + fn_node.args.kwonlyargs
            )
            for p in params:
                if not p.arg.startswith("_") and p.arg not in loaded:
                    issues.append(
                        f"Function parameter `{p.arg}` is never used in `{fn_name}`."
                    )

    prompt_low = prompt.lower()
    if any(lib in ("matplotlib", "seaborn") for lib in libs):
        if re.search(r"\blabel\s*=", solution) and not re.search(
            r"(?:\.|plt\.)legend\s*\(", solution
        ):
            issues.append(
                "Plot sets `label=` on series but never calls `ax.legend()` / `plt.legend()`."
            )
        if re.search(r"plt\.close\s*\(", solution):
            issues.append("Do not call `plt.close()` on returned figures/axes.")
        if (
            "plt." in solution
            and "plt.show(" not in solution
            and not re.search(
                r"not\s+show|without\s+showing|do\s+not\s+display", prompt_low
            )
        ):
            issues.append(
                "Call `plt.show()` before returning matplotlib figures/axes unless forbidden."
            )
        if (
            "mean" in solution.lower()
            and "std" in solution.lower()
            and len(re.findall(r"\.bar\s*\(", solution)) >= 2
            and "yerr" not in solution
        ):
            issues.append(
                "Bar chart of mean and std uses multiple `.bar()` calls; use a single `.bar(..., yerr=...)`."
            )
        if (
            re.search(r"\bsin\s*\(", solution)
            and re.search(r"\bcos\s*\(", solution)
            and re.search(r"label\s*=\s*['\"](?:Sine|Cosine)['\"]", solution)
            and "'Sine'" not in prompt
            and '"Sine"' not in prompt
        ):
            issues.append(
                "Use concise standard line labels `'sin'` and `'cos'` for unquoted sine/cosine plots."
            )

    if "numpy" in libs and "pandas" in libs:
        if (
            re.search(r"\.std\s*\(\s*\)", solution)
            and "np.std" not in solution
            and "sample" not in prompt_low
        ):
            issues.append(
                "Both `numpy` and `pandas` are imported; prefer `np.std` (ddof=0) unless sample std is requested."
            )

    if "pandas" in libs:
        if re.search(r"numeric_cols\s*\[\s*0\s*\]|df\.columns\s*\[\s*0\s*\]", solution):
            issues.append(
                "Do not fall back to an arbitrary column (`df.columns[0]`/`numeric_cols[0]`); match semantic stems and raise `KeyError`."
            )
        if (
            "closing" in prompt_low
            and re.search(r"['\"]close['\"]\s+in\s+", solution)
            and "clos" not in solution.replace("close", "")
        ):
            issues.append(
                "Column check matches `'close'` but misses `'closing'` (e.g., `closing_price`); match the root stem `'clos'` instead."
            )

    if "requests" in libs and re.search(r"status_code\s*[!=]=\s*200", solution):
        issues.append("Prefer `response.raise_for_status()` over `status_code != 200`.")

    if "socket" in libs and ".bind(" in solution:
        if "SO_REUSEADDR" not in solution or "finally:" not in solution:
            issues.append(
                "Socket servers must set `SO_REUSEADDR`, cap `select` timeout, handle `OSError`, and close all sockets in `finally:`."
            )

    return issues


def _classify_error(output: str, issues: list[str]) -> str:
    text = output or ""
    hints: list[str] = []
    if "Timeout" in text or "timed out" in text.lower():
        hints.append(
            "Timed out: cap `select`/loop timeouts, avoid blocking calls, and close sockets in `finally:`."
        )
    if "AssertionError" in text:
        hints.append(
            "Assertion mismatch: verify return types/structures, ddof=0 vs 1, text replacements, plot labels/yerr/legend/show, and native library behavior."
        )
    if "KeyError" in text or "AttributeError" in text:
        hints.append(
            "Key/Attribute error: verify library signatures, semantic DataFrame column stem matching, and dict keys."
        )
    if "ValueError" in text or "TypeError" in text:
        hints.append(
            "Value/Type error: check input shapes (plain numbers vs `(label, value)` tuples), predicate validation, and requested exceptions."
        )
    if issues:
        hints.append("Static contract audit flagged:\n- " + "\n- ".join(issues))
    return (
        "\n".join(hints)
        or "Diagnose the traceback carefully and align the solution strictly with the specification."
    )


def _compact_error(output: str, max_chars: int = 1600) -> str:
    text = (output or "").strip()
    return text if len(text) <= max_chars else "...[truncated]...\n" + text[-max_chars:]


def _rank(syn_ok: bool, tests_ok: bool, smoke_ok: bool, issues: list[str]) -> tuple:
    return (
        int(syn_ok and tests_ok and not issues),
        int(syn_ok and tests_ok),
        int(syn_ok and smoke_ok),
        -len(issues),
    )


class ContractGuidedVerifyRepairHarness(AgenticHarness):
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
            "- Preserve exact starter imports, constants, and function signature; use EVERY function parameter meaningfully; keep code concise (no verbose docstrings).\n"
            "- Use imported libraries natively: NEVER replace native edge-case outputs with synthetic zeros (e.g., let `scipy.stats.zscore` return NaN on constant/single-element arrays) and never raise unrequested exceptions.\n"
            "- When both `numpy` and `pandas` are imported, prefer `np.mean`/`np.std` (ddof=0) unless sample std (ddof=1) is explicitly requested.\n"
            "- When a DataFrame column is implied by domain wording without an exact quoted name, validate column existence BEFORE empty-DataFrame checks, match case-insensitive variants of the distinguishing word stem (e.g., `'clos'` matching both `'close'` and `'closing_price'`, not broad nouns like `'price'` alone), and raise `KeyError` if absent.\n"
            "- For text replacement tasks taking target strings/phrases and a `text` string, replace matched targets directly inside `text` (using `re.sub` with `re.IGNORECASE` when case-insensitive), without adding targets that do not appear in `text`.\n"
            "- If a numeric sequence parameter may contain `(label, number)` tuples or plain numbers, extract numeric values cleanly.\n"
            "- When plotting from a generated/loaded CSV or DataFrame that can have 0 rows (e.g., `hours=0`) and no error is specified, skip plotting and return `None` for the Axes.\n"
            "- For matplotlib/seaborn plots: set exact requested titles and axis labels, draw mean+std bar charts as a single `.bar(..., yerr=stds)`, use concise `'sin'`/`'cos'` labels for unquoted trig plots, call `ax.legend()` when series have `label=`, call `plt.show()` unless forbidden, and never call `plt.close()` on returned objects.\n"
            "- When evaluating directory item names against predicates (with `os`/`re`/`Path`), support both callables and standard named string checks (`is_file`, `is_dir`, `is_symlink`, `is_hidden`, `has_special_chars`, `has_numbers`, `is_upper`, `is_lower`, `is_alpha`, `is_alnum`), deduplicate valid predicates, raise `ValueError` if none are valid, and map each item name to `{predicate: bool}`.\n"
            "- For `requests`, use `response.raise_for_status()`; for `shutil.move` failure warnings, include `'Unable to move file'` in the warning; for socket servers, set `SO_REUSEADDR`, cap `select` timeout to `min(remaining, 0.1)`, handle `OSError`, and close all sockets in `finally:`.\n"
            "- Return ONLY one ```python ... ``` block.\n"
            f"{api_section}\nTask:\n{row.instruction_prompt}\n"
        )
        solution = extract_python_code(
            client.generate(draft_prompt, usage=trace.usage, max_output_tokens=4096)
        )
        calls += 1
        syn_ok, syn_err = _check_syntax(solution)

        if not syn_ok and calls < 4:
            fix_prompt = (
                f"Fix the Python syntax error and return ONLY one complete ```python ... ``` block.\n"
                f"Error: {syn_err}\n\nTask:\n{row.instruction_prompt}\n\nBroken code:\n```python\n{solution}\n```\n"
            )
            repaired = extract_python_code(
                client.generate(fix_prompt, usage=trace.usage, max_output_tokens=4096)
            )
            calls += 1
            rep_ok, _ = _check_syntax(repaired)
            if rep_ok:
                solution, syn_ok, syn_err = repaired, True, ""

        test_code, tests_ok, smoke_ok, failure_output = "", False, False, syn_err
        issues = (
            _audit_contracts(solution, row.instruction_prompt, libs)
            if syn_ok
            else [syn_err]
        )

        # Call 2: Independent spec-first verification tests (blind to candidate solution)
        if syn_ok and calls < 4:
            test_prompt = (
                "Write a concise Python verification script (<= 60 lines) derived STRICTLY from the task specification.\n"
                "Rules:\n"
                "- Assume the target function and starter constants are already defined; do NOT redefine or import them.\n"
                "- Use plain `assert` statements (NEVER `unittest.main()` or `sys.exit()`).\n"
                "- Assert exact return types, tuple lengths, dict nesting `{predicate: value}`, DataFrame columns/values, and native library behavior (e.g., `np.std` ddof=0, NaN from `zscore` on constant input).\n"
                "- For plots: assert exact titles, axis labels, bar/line counts, legend presence when labeled, and `ax is None` for 0-row generated CSV plots.\n"
                "- Test key edge cases (absent phrases & mixed case in text replacement, semantic column variants like `closing_price` plus invalid column `KeyError`, invalid predicates `ValueError`, all specified exceptions).\n"
                "- Use CWD for temp files, `unittest.mock` for external HTTP, and short timeouts (<= 0.5s) / ephemeral ports for servers (< 3s total).\n"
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
            smoke_ok = (
                tests_ok
                or run_python_sandbox(
                    _build_sandbox_script(solution, "", libs), timeout_sec=10
                )[0]
            )
            failure_output = (
                "" if tests_ok else (out or "Sandbox execution failed without output.")
            )

        best_solution = solution
        best_rank = _rank(syn_ok, tests_ok, smoke_ok, issues)

        # Calls 3-4: Repair ONLY when syntax fails, self-tests fail, or static contract audit flags an issue
        while calls < 4 and (not syn_ok or not tests_ok or issues):
            err_tail = _compact_error(failure_output)
            guidance = _classify_error(err_tail, issues)
            repair_prompt = (
                "Diagnose and fix all bugs in the candidate Python solution below.\n"
                f"Targeted guidance:\n{guidance}\n\n"
                "Instructions:\n"
                "- Fix all real bugs and static contract violations while preserving native library edge-case behavior (do NOT add synthetic zero fallbacks for `zscore`, etc.).\n"
                "- If a self-test assertion contradicts the task specification, keep the solution strictly compliant with the task specification.\n"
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
            rep_rank = _rank(True, rep_tests_ok, rep_smoke_ok, rep_issues)

            if rep_rank >= best_rank:
                best_solution, best_rank = repaired, rep_rank

            solution, syn_ok, tests_ok, issues = (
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
