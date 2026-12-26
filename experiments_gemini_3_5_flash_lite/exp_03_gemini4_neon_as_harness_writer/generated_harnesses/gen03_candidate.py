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


def _starter_import_aliases(prompt: str) -> set[str]:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", prompt, flags=re.DOTALL)
    starter = blocks[-1] if blocks else ""
    aliases: set[str] = set()
    try:
        tree = ast.parse(starter)
    except SyntaxError:
        return aliases
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name != "*":
                    aliases.add(a.asname or a.name)
    return aliases


def _audit_code(
    solution: str, prompt: str, libs: list[str]
) -> tuple[list[str], list[str]]:
    hard: list[str] = []
    soft: list[str] = []
    try:
        tree = ast.parse(solution)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"], []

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
            hard.append(f"Missing required function definition `{fn_name}`.")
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
                    hard.append(
                        f"Function parameter `{p.arg}` is never used in `{fn_name}`."
                    )

    body_loads = {
        n.id
        for stmt in tree.body
        if not isinstance(stmt, (ast.Import, ast.ImportFrom))
        for n in ast.walk(stmt)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    unused_imports = sorted(_starter_import_aliases(prompt) - body_loads)
    if unused_imports:
        soft.append(
            f"Starter import(s) {unused_imports} are unused; verify whether the spec implies using them "
            "(e.g., `re` for pattern/name checks or string conditions)."
        )

    if any(lib in ("matplotlib", "seaborn") for lib in libs):
        if re.search(r"\blabel\s*=", solution) and not re.search(
            r"(?:\.|plt\.)legend\s*\(", solution
        ):
            hard.append(
                "Plot sets `label=` on series but never calls `ax.legend()` / `plt.legend()`."
            )
        if re.search(r"plt\.close\s*\(", solution):
            hard.append("Do not call `plt.close()` on returned figures/axes.")
        if (
            "mean" in solution.lower()
            and "std" in solution.lower()
            and len(re.findall(r"\.bar\s*\(", solution)) >= 2
            and "yerr" not in solution
        ):
            hard.append(
                "Bar chart of mean and std uses multiple `.bar()` calls; prefer a single `.bar(..., yerr=...)`."
            )

    if "numpy" in libs and "pandas" in libs:
        if re.search(r"\.std\s*\(\s*\)", solution) and "np.std" not in solution:
            hard.append(
                "Both `numpy` and `pandas` are imported; prefer `np.std` (ddof=0) unless sample std is requested."
            )

    if "pandas" in libs:
        if re.search(r"numeric_cols\s*\[\s*0\s*\]|df\.columns\s*\[\s*0\s*\]", solution):
            hard.append(
                "Do not fall back to an arbitrary column (`df.columns[0]`/`numeric_cols[0]`); match semantic stems/variants and raise `KeyError` if absent."
            )
        if re.search(r"in\s+str\([^)]+\)\.lower\(\)|in\s+\w+\.lower\(\)", solution):
            soft.append(
                "Substring column check detected: ensure word stems and snake_case/spaced variants match (e.g., gerund and root forms)."
            )

    if "requests" in libs and re.search(r"status_code\s*[!=]=\s*200", solution):
        hard.append("Prefer `response.raise_for_status()` over `status_code != 200`.")

    if "socket" in libs and ".bind(" in solution:
        if "SO_REUSEADDR" not in solution or "finally:" not in solution:
            hard.append(
                "Socket servers must set `SO_REUSEADDR`, cap `select` timeout, handle socket errors, and close all sockets in `finally:`."
            )

    return hard, soft


def _compact_error(output: str, max_chars: int = 1600) -> str:
    text = (output or "").strip()
    return text if len(text) <= max_chars else "...[truncated]...\n" + text[-max_chars:]


def _rank(
    syn_ok: bool, tests_ok: bool, smoke_ok: bool, hard: list[str], soft: list[str]
) -> tuple:
    return (
        int(syn_ok and tests_ok and not hard),
        int(syn_ok and tests_ok),
        int(syn_ok and smoke_ok),
        -len(hard),
        -len(soft),
    )


class DualAuditVerifyRepairHarness(AgenticHarness):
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
            "- Use imported libraries natively: keep native edge-case outputs (e.g., `scipy.stats.zscore` NaN on constant arrays) and never raise unrequested exceptions.\n"
            "- When both `numpy` and `pandas` are imported, prefer `np.mean`/`np.std` (ddof=0) unless sample std (ddof=1) is explicitly requested.\n"
            "- When a DataFrame column is implied by domain wording without a quoted name, match normalized case-insensitive/snake_case variants AND word stems (e.g., both root and `-ing` forms) and raise `KeyError` if none match.\n"
            "- When plotting mean and standard deviation in a bar chart, draw bars for means with `yerr=stds` rather than separate adjacent bars for std.\n"
            "- When generating/loading a DataFrame to plot, if the DataFrame is empty (e.g., 0 rows/hours) and no error is specified, skip plotting and return `None` for the Axes/Figure.\n"
            "- For plots: set exact requested titles/axis labels, call `ax.legend()` when series have `label=`, use concise standard labels (`'sin'`, `'cos'`) for unquoted trig curves, call `plt.show()` unless forbidden, never call `plt.close()` on returned objects.\n"
            "- For case-insensitive text matching/replacement, use `re.IGNORECASE` directly on original text without unconditionally lowercasing output text.\n"
            "- If a numeric sequence parameter may contain `(label, number)` tuples or plain numbers, extract numeric values cleanly.\n"
            "- When evaluating items against multiple predicates/checks (note starter imports like `re` for string/regex conditions), validate predicates (raising `ValueError` if none are valid), deduplicate them, and map each item to `{predicate: result}`.\n"
            "- For `requests`, use `response.raise_for_status()`; for socket servers, set `SO_REUSEADDR`, cap `select` timeout (`min(remaining, 0.1)`), handle `OSError`, and close all sockets in `finally:`.\n"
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
                f"Error: {syn_err}\n\nTask:\n{row.instruction_prompt}\n\nCode:\n```python\n{solution}\n```\n"
            )
            repaired = extract_python_code(
                client.generate(fix_prompt, usage=trace.usage, max_output_tokens=4096)
            )
            calls += 1
            rep_ok, _ = _check_syntax(repaired)
            if rep_ok:
                solution, syn_ok, syn_err = repaired, True, ""

        test_code, tests_ok, smoke_ok, failure_output = "", False, False, syn_err
        hard, soft = (
            _audit_code(solution, row.instruction_prompt, libs)
            if syn_ok
            else ([syn_err], [])
        )

        # Call 2: Independent spec-first verification tests (does not see candidate solution)
        if syn_ok and calls < 4:
            test_prompt = (
                "Write a concise Python verification script (<= 60 lines) derived STRICTLY from the task specification.\n"
                "Rules:\n"
                "- Assume target function and starter constants are already defined; do NOT redefine or import them.\n"
                "- Use plain `assert` statements (NEVER `unittest.main()` or `sys.exit()`).\n"
                "- Assert exact return types, tuple lengths, dict nesting `{predicate: value}`, DataFrame columns/values, and native library behavior.\n"
                "- For plots: assert exact titles, axis labels, bar/line counts, legend presence, and `ax is None` when empty DataFrame input is plausible.\n"
                "- Test edge cases (zero/empty inputs, mixed-case multi-word text, column name variants, invalid inputs) and all specified exceptions.\n"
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
        best_rank = _rank(syn_ok, tests_ok, smoke_ok, hard, soft)

        # Call 3 (when passing): Spec-audit & subtle-edge-case review instead of stopping early
        if calls < 4 and syn_ok and tests_ok and not hard:
            notes = ("\nStatic review notes:\n- " + "\n- ".join(soft)) if soft else ""
            audit_prompt = (
                "Critically audit the candidate Python solution against EVERY requirement and subtle edge case in the task specification.\n"
                "Check carefully for:\n"
                "1. Unused parameters or starter imports that signal missed requirements (e.g., string/regex predicates or phrase replacements).\n"
                "2. Domain DataFrame column resolution: ensure both root and inflected/snake_case/spaced variants match (e.g., `closing_price` AND `Close`), while raising `KeyError` on unrelated columns.\n"
                "3. Plot conventions: mean+std bar charts using `yerr=stds`, concise `'sin'`/`'cos'` labels for unquoted trig plots, exact titles/labels/legend, returning `None` for Axes when DataFrame is empty (e.g., 0 rows/hours).\n"
                "4. Case-insensitive string ops preserving original casing via `re.IGNORECASE`, exact return types/dict nesting, exceptions, and socket/resource cleanup.\n"
                "ONLY modify the code if you find a concrete bug or edge-case gap; otherwise return it unchanged.\n"
                "Return ONLY one ```python ... ``` block (no test code).\n"
                f"{notes}\n{api_section[:1400]}\nTask:\n{row.instruction_prompt}\n\n"
                f"Candidate solution:\n```python\n{solution}\n```\n"
            )
            raw_audit = client.generate(
                audit_prompt, usage=trace.usage, max_output_tokens=4096
            )
            calls += 1
            audited = extract_python_code(raw_audit)
            aud_syn_ok, aud_syn_err = _check_syntax(audited)
            if aud_syn_ok and audited.strip() != solution.strip():
                aud_hard, aud_soft = _audit_code(audited, row.instruction_prompt, libs)
                aud_tests_ok, aud_out = run_python_sandbox(
                    _build_sandbox_script(audited, test_code, libs), timeout_sec=10
                )
                aud_smoke_ok = (
                    aud_tests_ok
                    or run_python_sandbox(
                        _build_sandbox_script(audited, "", libs), timeout_sec=10
                    )[0]
                )
                aud_rank = _rank(True, aud_tests_ok, aud_smoke_ok, aud_hard, aud_soft)
                if aud_rank >= best_rank:
                    best_solution, best_rank = audited, aud_rank
                solution, syn_ok, tests_ok, hard, soft = (
                    audited,
                    True,
                    aud_tests_ok,
                    aud_hard,
                    aud_soft,
                )
                failure_output = (
                    "" if aud_tests_ok else (aud_out or "Sandbox execution failed.")
                )
            elif not aud_syn_ok:
                failure_output = aud_syn_err

        # Calls 3-4 (when failing or contract issues remain): Targeted repair loop
        while calls < 4 and (not syn_ok or not tests_ok or hard):
            err_tail = _compact_error(failure_output)
            audit_block = ""
            if hard or soft:
                audit_block = (
                    "Static audit findings:\n- " + "\n- ".join(hard + soft) + "\n\n"
                )
            repair_prompt = (
                "Diagnose and fix all bugs in the candidate Python solution below.\n"
                f"{audit_block}"
                "Instructions:\n"
                "- Fix API/signature mismatches, unused parameters, return types/dict structures, ddof/normalization, column matching, plot elements (`yerr`, titles, labels, legend, empty-DataFrame `None`), casing, exceptions, and cleanup.\n"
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
            raw_rep = client.generate(
                repair_prompt, usage=trace.usage, max_output_tokens=4096
            )
            calls += 1
            repaired = extract_python_code(raw_rep)
            rep_syn_ok, rep_syn_err = _check_syntax(repaired)
            if not rep_syn_ok:
                failure_output = rep_syn_err
                continue
            rep_hard, rep_soft = _audit_code(repaired, row.instruction_prompt, libs)
            rep_tests_ok, rep_out = run_python_sandbox(
                _build_sandbox_script(repaired, test_code, libs), timeout_sec=10
            )
            rep_smoke_ok = (
                rep_tests_ok
                or run_python_sandbox(
                    _build_sandbox_script(repaired, "", libs), timeout_sec=10
                )[0]
            )
            rep_rank = _rank(True, rep_tests_ok, rep_smoke_ok, rep_hard, rep_soft)
            if rep_rank >= best_rank:
                best_solution, best_rank = repaired, rep_rank
            solution, syn_ok, tests_ok, hard, soft = (
                repaired,
                True,
                rep_tests_ok,
                rep_hard,
                rep_soft,
            )
            failure_output = (
                "" if rep_tests_ok else (rep_out or "Sandbox execution failed.")
            )

        trace.final_solution = best_solution
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
