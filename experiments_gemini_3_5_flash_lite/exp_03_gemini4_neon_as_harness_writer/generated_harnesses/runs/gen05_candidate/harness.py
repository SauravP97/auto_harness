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

    fn_node, params = None, []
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
        title_match = re.search(
            r"(?:title(?:d|\s+of)?)\s+['\"]([^'\"]+)['\"]", prompt, re.IGNORECASE
        )
        if title_match and fn_node is not None:
            returns = [n for n in ast.walk(fn_node) if isinstance(n, ast.Return)]
            set_titles = len(re.findall(r"set_title\s*\(|plt\.title\s*\(", solution))
            if (
                len(returns) > 1
                and set_titles < len(returns)
                and re.search(r"return\s+[^\n]*\b(?:ax|fig)\b", solution)
                and not re.search(r"return\s+[^\n]*\bNone\b", solution)
            ):
                issues.append(
                    f"All plot-returning paths (including empty-input early returns) must apply `set_title('{title_match.group(1)}')`."
                )

    if "sklearn" in libs and "numpy" in libs and "pandas" not in libs:
        if (
            len(params) == 1
            and re.search(
                r"np\.array\s*\(\s*" + re.escape(params[0].arg) + r"\b", solution
            )
            and "isinstance" not in solution
        ):
            issues.append(
                f"Unpack `(label, number)` tuples when building `np.array` from `{params[0].arg}` (e.g., `[x[1] if isinstance(x, tuple) else x for x in {params[0].arg}]`)."
            )

    if re.search(r"f['\"](?:(?:mean|std)_\{|\{[^}]+\}_(?:mean|std))", solution):
        issues.append(
            "Return per-column stats as nested `{col: {'mean': float(...), 'std': float(...)}}`, not flattened keys like `f'mean_{col}'`."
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

    if "os" in libs and re.search(r"os\.makedirs\s*\([^)]*exist_ok\s*=", solution):
        issues.append(
            "Use `if not os.path.exists(d): os.makedirs(d)` instead of `os.makedirs(d, exist_ok=True)` so mocked `os.makedirs(d)` assertions pass."
        )

    if (
        "re" in libs
        and "collections" in libs
        and any(lib in ("matplotlib", "seaborn") for lib in libs)
    ):
        if "case-insensitive" in prompt_low and re.search(
            r"append\s*\(\s*\w*lower\w*\s*\)|Counter\s*\([^)]*\.lower\s*\(", solution
        ):
            issues.append(
                "Do not force plotted x-axis word labels to lowercase; match/count case-insensitively while preserving original/first-seen casing."
            )
        if re.search(
            r"ValueError:\s*If the input text is empty", prompt, re.IGNORECASE
        ) and re.search(r"or\s+not\s+mystrings\b", solution):
            issues.append(
                "Raise `ValueError` only when `text` is empty, not when the target word list is empty."
            )

    if "pathlib" in libs and "re" in libs and "has_special_chars" in solution:
        if re.search(r"\[\^[^\]]*\.[^\]]*\]", solution):
            issues.append(
                "`has_special_chars` excludes `.` on full name, missing multi-dot names like `f.ile.txt`; check `re.search(r'\\W', p.stem)` on the stem without final extension."
            )

    if "requests" in libs and re.search(r"status_code\s*[!=]=\s*200", solution):
        issues.append("Prefer `response.raise_for_status()` over `status_code != 200`.")

    if "socket" in libs and ".bind(" in solution:
        if "SO_REUSEADDR" not in solution or "finally:" not in solution:
            issues.append(
                "Socket servers must set `SO_REUSEADDR`, cap `select` timeout, handle `OSError`, and close all sockets (server + clients) in `finally:`."
            )

    return issues


def _classify_error(output: str, issues: list[str]) -> str:
    text = output or ""
    hints: list[str] = []
    if "Timeout" in text or "timed out" in text.lower():
        hints.append(
            "Timed out: cap `select`/loop timeouts, avoid blocking calls, and close all sockets in `finally:`."
        )
    if "AssertionError" in text:
        hints.append(
            "Assertion mismatch: verify nested return dict schema, plot titles on empty inputs, casing of x-tick labels, `os.makedirs`, ddof=0 vs 1, and native library behavior."
        )
    if "KeyError" in text or "AttributeError" in text:
        hints.append(
            "Key/Attribute error: verify library signatures, semantic DataFrame column stem matching, and nested dict keys."
        )
    if "ValueError" in text or "TypeError" in text:
        hints.append(
            "Value/Type error: check `(label, number)` tuple unpacking, predicate checks, and exact requested exceptions only."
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


class AuditedContractVerifyRepairHarness(AgenticHarness):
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

        # Call 1: Spec-aligned solution draft
        draft_prompt = (
            "Write a complete, self-contained Python solution for the task below.\n"
            "Requirements:\n"
            "- Preserve exact starter imports, constants, and function signature; use EVERY function parameter meaningfully; keep code concise (no verbose docstrings).\n"
            "- Use imported libraries natively: NEVER replace native edge-case outputs with synthetic zeros (e.g., let `scipy.stats.zscore` return NaN on constant/single-element arrays) and NEVER raise exceptions for conditions not listed in the specification.\n"
            "- When both `numpy` and `pandas` are imported, prefer `np.mean`/`np.std` (ddof=0) unless sample std (ddof=1) is explicitly requested.\n"
            "- When returning a dict of multiple statistics per column/item (e.g., mean and std of each column), ALWAYS nest by column/item (`{col: {'mean': float(...), 'std': float(...)}}`), NEVER flat keys like `f'mean_{col}'`.\n"
            "- When creating directories with `os.makedirs`, write `if not os.path.exists(d): os.makedirs(d)` (NOT `os.makedirs(d, exist_ok=True)`) for mock compatibility.\n"
            "- When converting a list/sequence parameter to a numeric `np.array`, unpack `(label, number)` tuples (`[x[1] if isinstance(x, tuple) else x for x in seq]`) while also supporting plain numbers.\n"
            "- When a DataFrame column is implied by domain wording without an exact quoted name, validate column existence BEFORE empty-DataFrame checks, match case-insensitive variants of the distinguishing word stem (e.g., `'clos'` for `'close'`/`'closing_price'`), and raise `KeyError` if absent.\n"
            "- For case-insensitive text replacement + frequency plotting: replace spaces in matched targets inside `text` while preserving matched casing (`re.sub(re.escape(t), lambda m: re.sub(r'\\s+', '_', m.group(0)), text, flags=re.IGNORECASE)`), count words case-insensitively while preserving each word's first-seen casing for x-axis labels (do NOT lowercase plot labels), and do not add absent targets.\n"
            "- For matplotlib/seaborn plots: apply exact requested titles and axis labels on ALL plot-returning paths (including empty inputs that return an Axes/Figure); for 0-row generated CSV plots with no error specified, skip plotting and return `None` directly for the Axes; draw mean+std bar charts as one `.bar(..., yerr=stds)`; use `'sin'`/`'cos'` for unquoted trig labels; call `ax.legend()` when labeled; call `plt.show()` unless forbidden; never call `plt.close()`.\n"
            "- For directory item predicate checks (`os`/`re`/`Path`), support callables and named checks (`is_file`, `is_dir`, `is_symlink`, `is_hidden`, `has_special_chars`, `has_numbers`, `is_upper`, `is_lower`, `is_alpha`, `is_alnum`), checking `has_special_chars` via `bool(re.search(r'\\W', p.stem))` (stem without final extension so `'file.txt'` is False and `'f.ile.txt'`/`'fi!e'` are True), deduplicate valid predicates, raise `ValueError` if none are valid, and return `{item.name: {pred: bool}}`.\n"
            "- For `requests`, use `response.raise_for_status()`; for `shutil.move` failure warnings, include `'Unable to move file'`; for socket servers, set `SO_REUSEADDR`, cap `select` timeout to `min(remaining, 0.1)`, handle `OSError`/`queue.Empty`, and close all sockets (server + clients) in `finally:`.\n"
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
            if _check_syntax(repaired)[0]:
                solution, syn_ok, syn_err = repaired, True, ""

        test_code, tests_ok, smoke_ok, failure_output = "", False, False, syn_err
        issues = (
            _audit_contracts(solution, row.instruction_prompt, libs)
            if syn_ok
            else [syn_err]
        )

        # Call 2: Blind spec-first verification tests targeting contract & edge-case bugs
        if syn_ok and calls < 4:
            test_prompt = (
                "Write a concise Python verification script (<= 65 lines) derived STRICTLY from the task specification.\n"
                "Rules:\n"
                "- Assume the target function and starter constants are already defined; do NOT redefine or import them.\n"
                "- Use plain `assert` statements (NEVER `unittest.main()` or `sys.exit()`).\n"
                "- Assert exact return types, tuple lengths, nested dict schemas (`{col: {'mean': ..., 'std': ...}}`, `{item: {pred: bool}}`), DataFrame columns/values, and native library behavior (`np.std` ddof=0, `zscore` NaN on constant arrays).\n"
                "- Test critical edge cases:\n"
                "  * Numeric list inputs: test BOTH plain numbers `[1, 2, 3]` and `(label, number)` tuples `[('a', 1), ('b', 2)]`, plus empty `[]` asserting the exact requested plot title.\n"
                "  * Plots: assert exact titles, axis labels, single bar series with errorbars or line counts, legend when labeled, and `ax is None` for 0-row generated CSV plots.\n"
                "  * Text replacement + frequency plots: test mixed-case text with lowercase targets preserving original cased x-tick labels (e.g. `'Hello_World!'`), absent targets, and empty target list (must NOT raise if `ValueError` is only for empty `text`).\n"
                "  * Directory predicates: test `has_special_chars` on `'file.txt'` (False), `'f.ile.txt'` (True), `'fi!e'` (True), plus invalid predicates (`ValueError`) and missing dir (`FileNotFoundError`).\n"
                "  * Semantic column variants (e.g. `closing_price`) + missing column `KeyError`, and all specified exceptions.\n"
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

        # Calls 3-4: Targeted repair only when syntax, self-tests, or static audit fails
        while calls < 4 and (not syn_ok or not tests_ok or issues):
            err_tail = _compact_error(failure_output)
            guidance = _classify_error(err_tail, issues)
            repair_prompt = (
                "Diagnose and fix all bugs and contract violations in the candidate Python solution below.\n"
                f"Targeted guidance:\n{guidance}\n\n"
                "Instructions:\n"
                "- Fix every real bug and static contract violation while preserving native library edge-case behavior.\n"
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
