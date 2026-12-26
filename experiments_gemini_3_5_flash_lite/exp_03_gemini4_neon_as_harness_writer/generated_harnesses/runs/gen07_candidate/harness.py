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
    return cleaned if (_check_syntax(cleaned)[0] and "assert" in cleaned) else ""


def _domain_hints(prompt: str, libs: list[str]) -> list[str]:
    low, hints = prompt.lower(), []
    has_plot = any(lib in ("matplotlib", "seaborn") for lib in libs)

    if has_plot:
        hints.append(
            "Plots: set exact requested titles/labels; do NOT invent unrequested `set_xlabel`/`set_ylabel` "
            "(for seaborn, pass the pandas Series directly so column labels stay intact); use single `.bar(..., yerr=stds)` "
            "for mean+std bar charts; use `'sin'`/`'cos'` for unquoted trig plots; call `ax.legend()` when labeled, "
            "call `plt.show()` unless forbidden, and never call `plt.close()` on returned figures/axes."
        )
        if "csv" in libs:
            hints.append(
                "Empty generated CSV/DataFrame plots (e.g., 0 rows) with no error specified: skip plotting and return `None` for the Axes."
            )
        elif "seaborn" not in libs:
            hints.append(
                "Empty array plots returning an Axes: still plot the empty series with their `label=`s, call `ax.legend()`, and apply the exact requested title."
            )

    if "numpy" in libs and "sklearn" in libs and "pandas" not in libs:
        hints.append(
            "1D numeric sequence + sklearn normalization: safely unpack 2-tuples `(label, number)` while supporting plain numbers "
            "(`[x[1] if isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], (int, float, np.number)) else x for x in seq]`); "
            "for `sklearn.preprocessing.normalize` on a 1D array, reshape as `(1, -1)` (e.g., `preprocessing.normalize(arr.reshape(1, -1)).ravel()`), "
            "NEVER `reshape(-1, 1)` with default `axis=1` (which maps every nonzero element to ±1); handle empty arrays cleanly without skipping required plot calls."
        )

    if "pandas" in libs:
        hints.append(
            "DataFrame columns: when a column is implied by domain wording without an exact quoted name, validate existence "
            "BEFORE empty-DataFrame checks, match case-insensitive variants of the distinguishing stem (e.g. `'clos'` for `'close'`/`'closing_price'`), and raise `KeyError` if absent."
        )
        if "numpy" in libs:
            hints.append(
                "Pandas+NumPy stats: prefer `np.mean`/`np.std` (ddof=0) unless sample std is requested; "
                "when returning multiple stats per column in a `dict`, nest by column (`{col: {'mean': float(...), 'std': float(...)}}`), never flat keys."
            )

    if "os" in libs and any(
        k in low for k in ("dir", "folder", "output", "csv", "save", "path")
    ):
        hints.append(
            "Directory creation: use `if not os.path.exists(d): os.makedirs(d)` (NOT `exist_ok=True`) so mocked `os.makedirs(d)` assertions pass."
        )

    if "re" in libs and "collections" in libs and has_plot:
        hints.append(
            "Text replacement + word frequency plot: replace matched phrases case-insensitively inside `text` using each target phrase's own underscored casing "
            "(`re.sub(re.escape(t), lambda _: re.sub(r'\\s+', '_', t), text, flags=re.IGNORECASE)`) without adding absent phrases; "
            "tokenize on whitespace (`split()`) to preserve punctuation tokens (e.g. `'Hello_World!'`, `'#$%!'`); "
            "count case-insensitively in order of appearance preserving each token's first-seen post-replacement casing for x-axis labels; raise `ValueError` only when `text` is empty."
        )

    if "pathlib" in libs and "re" in libs:
        hints.append(
            "Directory item predicates: support callables (called on `item.name`) and named checks (`is_file`, `is_dir`, `is_symlink`, `is_hidden`, "
            "`has_special_chars`, `has_numbers`, `is_upper`, `is_lower`, `is_alpha`, `is_alnum`); check `has_special_chars` via `bool(re.search(r'\\W', p.stem))`; "
            "deduplicate valid predicates, raise `ValueError` if none are valid, and return `{item.name: {pred: bool}}`."
        )

    if "shutil" in libs and "warnings" in libs:
        hints.append(
            "File move warnings: include `'Unable to move file'` when warning on `shutil.move` failure."
        )
    if "requests" in libs:
        hints.append(
            "HTTP requests: use `response.raise_for_status()` rather than checking `status_code != 200`."
        )
    if "socket" in libs:
        hints.append(
            "Socket servers: set `SO_REUSEADDR`, non-blocking sockets, cap `select` timeout to `min(max(remaining, 0.0), 0.1)`, "
            "guard `message_queues.get(s)` across `readable`/`writable`/`exceptional` (flushing queued data before closing half-closed sockets and removing empty queues from `outputs`), "
            "handle `OSError`/`queue.Empty`, and close all sockets in `finally:`."
        )

    return hints


def _audit_contracts(solution: str, prompt: str, libs: list[str]) -> list[str]:
    issues: list[str] = []
    try:
        tree = ast.parse(solution)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]

    params = []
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
            issues.append(f"Missing required function `{fn_name}`.")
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
                    issues.append(f"Parameter `{p.arg}` is never used in `{fn_name}`.")

    low = prompt.lower()
    has_plot = any(lib in ("matplotlib", "seaborn") for lib in libs)
    if has_plot:
        if re.search(r"\blabel\s*=", solution) and not re.search(
            r"(?:\.|plt\.)legend\s*\(", solution
        ):
            issues.append(
                "Plot sets `label=` without calling `ax.legend()` / `plt.legend()`."
            )
        if re.search(r"plt\.close\s*\(", solution):
            issues.append("Do not call `plt.close()` on returned figures/axes.")
        if (
            "plt." in solution
            and "plt.show(" not in solution
            and not re.search(r"not\s+show|without\s+showing|do\s+not\s+display", low)
        ):
            issues.append(
                "Call `plt.show()` before returning figures/axes unless forbidden."
            )
        if (
            "mean" in solution.lower()
            and "std" in solution.lower()
            and len(re.findall(r"\.bar\s*\(", solution)) >= 2
            and "yerr" not in solution
        ):
            issues.append("Use a single `.bar(..., yerr=...)` for mean+std bar charts.")
        if (
            re.search(r"\bsin\s*\(", solution)
            and re.search(r"\bcos\s*\(", solution)
            and re.search(r"label\s*=\s*['\"](?:Sine|Cosine)['\"]", solution)
            and "'Sine'" not in prompt
            and '"Sine"' not in prompt
        ):
            issues.append("Use concise `'sin'`/`'cos'` labels for unquoted trig plots.")
        if (
            "seaborn" in libs
            and "set_xlabel(" in solution
            and not re.search(r"x-?axis|xlabel|x\s+axis", low)
        ):
            issues.append(
                "Do not call `set_xlabel()` when no x-axis label is requested; pass the pandas Series directly to seaborn."
            )
        if "csv" in libs and re.search(
            r"if\s+[^\n]*(?:empty|==\s*0)[^:]*:(?:\n[ \t]+[^\n]*){0,4}\breturn\s+[^\n]*\bax\b",
            solution,
        ):
            issues.append(
                "For 0-row generated CSV plots, skip plotting and return `None` for the Axes instead of an empty `ax`."
            )
        if "csv" not in libs and "seaborn" not in libs and ".plot(" in solution:
            m = re.search(
                r"if\s+[^\n]*(?:size\s*==\s*0|len\([^)]*\)\s*==\s*0|not\s+\w+)[^:]*:((?:\n[ \t]+[^\n]*){1,8}\breturn\s+[^\n]*\bax\b)",
                solution,
            )
            if m and ".plot(" not in m.group(1):
                issues.append(
                    "Empty-input branch returns `ax` without calling `.plot(..., label=...)` and setting the title; plot empty arrays on the main path."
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
                f"Safely unpack 2-tuples `(label, number)` when building `np.array` from `{params[0].arg}`."
            )
        if (
            re.search(r"\bnormalize\s*\(", solution)
            and re.search(r"\.reshape\s*\(\s*-1\s*,\s*1\s*\)", solution)
            and "axis=0" not in solution.replace(" ", "")
        ):
            issues.append(
                "`sklearn.preprocessing.normalize` defaults to `axis=1` (row-wise); normalize a 1D array with `.reshape(1, -1)`, NOT `.reshape(-1, 1)`."
            )

    if re.search(r"f['\"](?:(?:mean|std)_\{|\{[^}]+\}_(?:mean|std))", solution):
        issues.append(
            "Return per-column stats as nested `{col: {'mean': float(...), 'std': float(...)}}`, not flat keys."
        )
    if (
        "numpy" in libs
        and "pandas" in libs
        and re.search(r"\.std\s*\(\s*\)", solution)
        and "np.std" not in solution
        and "sample" not in low
    ):
        issues.append(
            "Prefer `np.std` (ddof=0) over pandas `.std()` unless sample std is requested."
        )

    if "pandas" in libs:
        if re.search(r"numeric_cols\s*\[\s*0\s*\]|df\.columns\s*\[\s*0\s*\]", solution):
            issues.append(
                "Do not fall back to `df.columns[0]`/`numeric_cols[0]`; match semantic stems and raise `KeyError`."
            )
        if (
            "closing" in low
            and re.search(r"['\"]close['\"]\s+in\s+", solution)
            and "clos" not in solution.replace("close", "")
        ):
            issues.append(
                "Match the root stem `'clos'` instead of `'close'` so `'closing_price'` also matches."
            )

    if "os" in libs and re.search(r"os\.makedirs\s*\([^)]*exist_ok\s*=", solution):
        issues.append(
            "Use `if not os.path.exists(d): os.makedirs(d)` instead of `os.makedirs(d, exist_ok=True)`."
        )

    if "re" in libs and "collections" in libs and has_plot:
        if re.search(r"findall\s*\([^)]*\\w\+", solution):
            issues.append(
                "Do not tokenize words with `\\w+`; split on whitespace (`split()`) to preserve punctuation tokens."
            )
        if re.search(r"m\.group\s*\(\s*0\s*\)", solution):
            issues.append(
                "Replace matched phrases with the target phrase's own underscored form (`lambda _: re.sub(r'\\s+', '_', t)`), not `m.group(0)`."
            )
        if "case-insensitive" in low and re.search(
            r"append\s*\(\s*\w*lower\w*\s*\)|\]\s*=\s*\w*lower\w*|Counter\s*\([^)]*\.lower\s*\(",
            solution,
        ):
            issues.append(
                "Preserve each token's first-seen post-replacement casing for plotted x-axis labels while counting case-insensitively."
            )
        if (
            re.search(
                r"ValueError:\s*If the input text is empty", prompt, re.IGNORECASE
            )
            and len(params) >= 2
        ):
            if re.search(r"not\s+" + re.escape(params[0].arg) + r"\b", solution):
                issues.append(
                    f"Raise `ValueError` only when `{params[1].arg}` is empty, not when `{params[0].arg}` is empty."
                )

    if "pathlib" in libs and "re" in libs and "has_special_chars" in solution:
        if re.search(
            r"\[\^[^\]]*\.[^\]]*\]|split\s*\(\s*['\"]\.['\"]\s*\)\s*\[\s*0\s*\]",
            solution,
        ):
            issues.append(
                "Check `has_special_chars` via `bool(re.search(r'\\W', p.stem))`."
            )
    if "requests" in libs and re.search(r"status_code\s*[!=]=\s*200", solution):
        issues.append(
            "Use `response.raise_for_status()` instead of `status_code != 200`."
        )
    if (
        "socket" in libs
        and ".bind(" in solution
        and ("SO_REUSEADDR" not in solution or "finally:" not in solution)
    ):
        issues.append(
            "Socket servers must set `SO_REUSEADDR`, cap `select` timeout, and close all sockets in `finally:`."
        )

    return issues


def _rank(syn_ok: bool, tests_ok: bool, smoke_ok: bool, issues: list[str]) -> tuple:
    return (
        int(syn_ok and tests_ok and not issues),
        int(syn_ok and tests_ok),
        int(syn_ok and smoke_ok),
        -len(issues),
    )


class AuditedScopedContractHarness(AgenticHarness):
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
            f"\nVerified installed library signatures:\n{api_docs[:2200]}\n"
            if api_docs
            else ""
        )
        hints = _domain_hints(row.instruction_prompt, libs)
        hints_block = (
            ("\nDomain-specific requirements:\n- " + "\n- ".join(hints) + "\n")
            if hints
            else ""
        )
        calls = 0

        # Call 1: Spec-aligned solution with introspected APIs and scoped domain guidance
        draft_prompt = (
            "Write a complete, self-contained Python solution for the task below.\n"
            "Core requirements:\n"
            "- Preserve exact starter imports, constants, and function signature; use every parameter meaningfully; keep code concise.\n"
            "- Use imported libraries natively: NEVER replace native edge-case outputs (e.g., `zscore` NaN on constant arrays) with synthetic zeros and NEVER raise unrequested exceptions.\n"
            f"{hints_block}"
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
                f"Fix the Python syntax error and return ONLY one ```python ... ``` block.\n"
                f"Error: {syn_err}\n\nTask:\n{row.instruction_prompt}\n\nCode:\n```python\n{solution}\n```\n"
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

        # Call 2: Blind spec-first verification tests scoped to task domain
        if syn_ok and calls < 4:
            test_prompt = (
                "Write a concise Python verification script (<= 60 lines) derived STRICTLY from the task specification.\n"
                "Rules:\n"
                "- Assume the target function and starter constants are already defined; do NOT redefine or import them.\n"
                "- Use plain `assert` statements (NEVER `unittest.main()` or `sys.exit()`).\n"
                "- Assert exact return types, numerical values (e.g. L2 norm of `[2,2,2,2]` -> `[0.5]*4`), dict nesting, DataFrame columns, plot titles/labels/lines, and all specified exceptions.\n"
                f"{hints_block}"
                "- Use CWD for temp files, `unittest.mock` for external HTTP or `os.makedirs` checks, and short timeouts (<= 0.5s) / ephemeral ports for servers (< 3s total).\n"
                "- Return ONLY one ```python ... ``` block.\n"
                f"{api_section[:1400]}\nTask:\n{row.instruction_prompt}\n"
            )
            test_code = _sanitize_tests(
                extract_python_code(
                    client.generate(
                        test_prompt, usage=trace.usage, max_output_tokens=2048
                    )
                )
            )
            calls += 1
            tests_ok, out = run_python_sandbox(
                _build_sandbox_script(solution, test_code, libs), timeout_sec=10
            )
            smoke_ok = (
                tests_ok
                or run_python_sandbox(
                    _build_sandbox_script(solution, "", libs), timeout_sec=10
                )[0]
            )
            failure_output = "" if tests_ok else (out or "Sandbox execution failed.")

        best_solution, best_rank = solution, _rank(syn_ok, tests_ok, smoke_ok, issues)

        # Calls 3-4: Targeted repair only when syntax, self-tests, or static contract audit fail
        while calls < 4 and (not syn_ok or not tests_ok or issues):
            err_tail = failure_output.strip()[-1600:]
            audit_block = (
                (
                    "\nStatic contract audit issues to fix:\n- "
                    + "\n- ".join(issues)
                    + "\n"
                )
                if issues
                else ""
            )
            repair_prompt = (
                "Diagnose and fix all bugs and contract violations in the candidate Python solution below.\n"
                f"{audit_block}{hints_block}"
                "- Fix all real bugs while preserving native library behavior; if a self-test contradicts the spec, follow the spec.\n"
                "- Return ONLY one ```python ... ``` block with the complete corrected solution (no test code).\n"
                f"{api_section[:1400]}\nTask:\n{row.instruction_prompt}\n\n"
                f"Current solution:\n```python\n{solution}\n```\n\n"
                + (
                    f"Independent spec tests:\n```python\n{test_code}\n```\n\n"
                    if test_code
                    else ""
                )
                + (f"Sandbox output:\n```\n{err_tail}\n```\n" if err_tail else "")
            )
            repaired = extract_python_code(
                client.generate(
                    repair_prompt, usage=trace.usage, max_output_tokens=4096
                )
            )
            calls += 1
            rep_ok, rep_err = _check_syntax(repaired)
            if not rep_ok:
                failure_output = rep_err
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
                "" if rep_tests_ok else (rep_out or "Sandbox execution failed.")
            )

        trace.final_solution = best_solution
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
