import ast
import re
import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
from auto_harness_with_tools import introspect_libs, parse_libs_field


class IntrospectAuditVerifyHarness(AgenticHarness):
    """Combines compact API introspection, AST auditing, spec-blind testing, and adaptive repair."""

    def _preamble(self, libs: list[str]) -> str:
        return "import matplotlib\nmatplotlib.use('Agg')\n" if any(
            lib in ("matplotlib", "seaborn") for lib in libs
        ) else ""

    def _run_sandbox(self, code: str, libs: list[str], timeout_sec: int = 10) -> tuple[bool, str]:
        return run_python_sandbox(f"{self._preamble(libs)}{code}", timeout_sec=timeout_sec)

    def _tail(self, text: str, limit: int = 1600) -> str:
        text = (text or "").strip()
        return text[-limit:] if len(text) > limit else text

    def _has_spec_exceptions(self, prompt: str) -> bool:
        return bool(re.search(
            r"\b(raises?|exception|ValueError|TypeError|FileNotFoundError|IOError|OSError|KeyError|IndexError|RuntimeError|ZeroDivisionError)\b",
            prompt,
        ))

    def _audit(self, prompt: str, code: str) -> tuple[list[str], list[str]]:
        crit, adv = [], []
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return [f"SyntaxError: {e}"], []

        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", prompt, re.S)
        starter = blocks[-1] if blocks else ""
        sig_m = re.search(r"^(def\s+(\w+)\s*\([^)]*\).*?):", starter, re.M | re.S)
        fn_name = sig_m.group(2) if sig_m else "task_func"
        fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
        if fn is None:
            return [f"Missing `def {fn_name}(...)` definition."], []

        actual_args = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]
        if sig_m:
            try:
                s_fn = ast.parse(f"{sig_m.group(1)}:\n    pass").body[0]
                exp_args = [a.arg for a in s_fn.args.posonlyargs + s_fn.args.args + s_fn.args.kwonlyargs]
                if exp_args and actual_args[:len(exp_args)] != exp_args:
                    crit.append(f"Signature mismatch: expected {exp_args}, got {actual_args}.")
            except SyntaxError:
                pass

        loaded = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        if "locals" not in loaded:
            for arg in actual_args:
                if not arg.startswith("_") and arg not in loaded:
                    crit.append(f"Parameter `{arg}` is never used inside `{fn_name}`.")

        if not self._has_spec_exceptions(prompt):
            for node in ast.walk(fn):
                if isinstance(node, ast.Raise) and node.exc is not None:
                    exc_id = getattr(node.exc.func, "id", "") if isinstance(node.exc, ast.Call) else getattr(node.exc, "id", "")
                    if exc_id in ("TypeError", "ValueError"):
                        crit.append(f"Spec defines no exceptions, but `{fn_name}` raises `{exc_id}`; remove unrequested guards.")
                        break

        for m in re.finditer(r"^\s*from\s+\S+\s+import\s+(.+)", starter, re.M):
            for item in m.group(1).split(","):
                alias = item.strip().split(" as ")[-1].strip()
                if alias.isidentifier() and alias not in loaded:
                    adv.append(f"Starter import `{alias}` is unused in `{fn_name}`.")
        for m in re.finditer(r"^([A-Z][A-Z0-9_]{2,})\s*=", starter, re.M):
            if m.group(1) not in loaded:
                adv.append(f"Starter constant `{m.group(1)}` is unused in `{fn_name}`.")
        return crit, adv

    def _run_tests(self, solution: str, libs: list[str], tests: str) -> tuple[int, int, int, int, str]:
        if not tests or re.search(r"^\s*def\s+task_func\s*\(", tests, re.M):
            return 0, 0, 0, 1, "Invalid or empty test script (or redefined target function)."
        clean_tests = re.sub(r"^\s*unittest\.main\s*\(.*?\)\s*$", "pass", tests, flags=re.M)
        sol_block = f"{self._preamble(libs)}{solution}\n"
        sol_end = sol_block.count("\n")
        runner = (
            "\nimport unittest as _ut, traceback as _tb\n"
            "_ut.main = lambda *a, **kw: None\n"
            f"\n{clean_tests}\n"
            "_p, _c, _a, _te, _logs, _cases = 0, 0, 0, 0, [], []\n"
            "for _n, _obj in list(globals().items()):\n"
            "    if _n.startswith('test_') and callable(_obj) and not isinstance(_obj, type):\n"
            "        _cases.append((_n, _obj))\n"
            "    elif isinstance(_obj, type) and issubclass(_obj, _ut.TestCase) and _obj is not _ut.TestCase:\n"
            "        for _m in dir(_obj):\n"
            "            if _m.startswith('test_') and callable(getattr(_obj, _m)):\n"
            "                def _mk(_cls=_obj, _mn=_m):\n"
            "                    def _r():\n"
            "                        _i = _cls(_mn); _i.setUp()\n"
            "                        try: getattr(_i, _mn)()\n"
            "                        finally: _i.tearDown()\n"
            "                    return _r\n"
            "                _cases.append((f'{_n}.{_m}', _mk()))\n"
            "if not _cases and callable(globals().get('run_tests')):\n"
            "    _cases.append(('run_tests', globals()['run_tests']))\n"
            "for _name, _fn in _cases:\n"
            "    try:\n"
            "        _fn(); _p += 1\n"
            "    except Exception as _e:\n"
            "        _fr = _tb.extract_tb(_e.__traceback__)\n"
            f"        _in_sol = any(_x.filename == __file__ and (_x.lineno or 0) <= {sol_end} for _x in _fr)\n"
            "        _is_a = isinstance(_e, AssertionError)\n"
            "        if _in_sol and not _is_a: _c += 1; _k = 'SOL_CRASH'\n"
            "        elif _is_a: _a += 1; _k = 'SOL_ASSERT'\n"
            "        else: _te += 1; _k = 'TEST_ERR'\n"
            "        _t = ''.join(_tb.format_exception(type(_e), _e, _e.__traceback__)[-4:])\n"
            "        _logs.append(f'[{_k}] {_name}: {type(_e).__name__}: {_e}\\n{_t}')\n"
            "print(f'__SUMMARY__ {_p} {_c} {_a} {_te}')\n"
            "if _logs: print('\\n'.join(_logs))\n"
        )
        _, out = run_python_sandbox(sol_block + runner, timeout_sec=10)
        m = re.search(r"__SUMMARY__\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", out or "")
        if not m:
            if "Timeout" in (out or ""):
                return 0, 1, 0, 0, self._tail(out)
            return 0, 0, 0, 1, self._tail(out)
        p, c, a, te = (int(m.group(i)) for i in range(1, 5))
        return p, c, a, te, self._tail(out.split(m.group(0), 1)[-1])

    def _draft(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, libs: list[str], api_docs: str) -> str:
        exc_rule = (
            "Raise the exact exceptions specified in the task under those exact conditions (note: in Python `bool` is a subclass of `int`, and check NaN/Inf/empty when validating)."
            if self._has_spec_exceptions(row.instruction_prompt)
            else "The spec defines NO exceptions: do NOT add strict `isinstance`/TypeError/ValueError guards that reject valid inputs."
        )
        api_sec = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Rules:\n"
            "- Preserve exact starter imports, constants, helpers, and function signature.\n"
            "- Use every starter import, constant, and parameter intentionally—they indicate expected types and behavior.\n"
            "- Follow the spec literally: do NOT apply unrequested transformations (e.g., lowercasing text unless asked).\n"
            f"- {exc_rule}\n"
            "- Handle degenerate edge cases without crashing: empty inputs/DataFrames/directories, empty/all-stopword corpora before model training, empty DataFrames before `.plot()`, categorical vs numeric columns, and RangeIndex vs DatetimeIndex.\n"
            "- When column names or container types are underspecified, handle common schemas flexibly (e.g., DatetimeIndex or named/positional columns).\n"
            f"Libraries: {', '.join(libs) if libs else 'stdlib'}\n"
            f"{api_sec}\nTask:\n{row.instruction_prompt}\n\n"
            "Return ONLY one ```python ... ``` block."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def _gen_tests(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, prev_err: str = "") -> str:
        retry_note = f"\nPrevious test script failed to load with:\n{prev_err[:600]}\nWrite simpler, valid tests.\n" if prev_err else ""
        prompt = (
            "Write 5 concise, independent Python test functions (`def test_*():`) from the specification below.\n"
            "Rules:\n"
            "- Assume the target function and starter constants are ALREADY in scope; NEVER redefine `task_func`.\n"
            "- Test ONLY objective spec requirements (never assert unspecified plot titles, arbitrary filenames, or exact random values).\n"
            "- Cover: (1) normal input & exact return types/shapes/columns/plot artists, "
            "(2) empty/boundary inputs (`[]`, `{}`, `''`, empty DataFrame/dir, all-stopword text if NLP), "
            "(3) input variety (non-default params, categorical vs numeric data, RangeIndex vs DatetimeIndex if pandas), "
            "(4) ONLY exceptions explicitly required by the spec.\n"
            "- Use `tempfile.TemporaryDirectory()` for files and `unittest.mock.patch` for network/SMTP/socket/getpass/input.\n"
            f"{retry_note}\nTask specification:\n{row.instruction_prompt}\n\n"
            "Return ONLY one ```python ... ``` block with the `test_*` functions and their imports."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage, max_output_tokens=2048))

    def _repair(
        self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, api_docs: str,
        solution: str, diag: str, crit: list[str], adv: list[str], fresh: bool = False
    ) -> str:
        notes = "\n".join(f"- {w}" for w in (crit + adv))
        notes_sec = f"\nStatic audit notes:\n{notes}\n" if notes else ""
        api_sec = f"\nInstalled API reference:\n{api_docs[:1800]}\n" if api_docs else ""
        mode = (
            "Write a clean, alternative implementation from scratch that avoids the previous failures."
            if fresh else
            "Diagnose the root cause and return a complete, fixed Python solution."
        )
        prompt = (
            f"{mode}\n"
            "- Preserve exact starter imports, constants, and function signature.\n"
            "- Always fix `[SOL_CRASH]` runtime exceptions, API mismatches, unused parameters, and static audit issues.\n"
            "- For `[SOL_ASSERT]`, fix genuine spec violations (return type/structure, edge cases, required exceptions) without hacking around arbitrary unspecified details.\n"
            f"{api_sec}{notes_sec}\nTask specification:\n{row.instruction_prompt}\n\n"
            f"Previous solution:\n```python\n{solution}\n```\n\n"
            f"Failure diagnostics:\n```\n{self._tail(diag)}\n```\n\n"
            "Return ONLY one ```python ... ``` block with the complete solution."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="IntrospectAuditVerifyHarness")
        libs = parse_libs_field(row.libs)
        try:
            api_docs = (introspect_libs(row.libs, row.instruction_prompt) or "")[:2200]
        except Exception:
            api_docs = ""

        def score(ok_b: bool, res: tuple[int, int, int, int, str], c: list[str], a: list[str]) -> tuple:
            p, cr, asrt, _, _ = res
            return (1 if ok_b else 0, -cr, -len(c), p, -asrt, -len(a))

        turns = 0
        sol = self._draft(client, trace, row, libs, api_docs)
        turns += 1
        best_sol = sol

        if sol:
            ok_base, err_base = self._run_sandbox(sol, libs)
            crit, adv = self._audit(row.instruction_prompt, sol)
            if not ok_base and turns < 4:
                rep = self._repair(client, trace, row, api_docs, sol, err_base, crit, adv)
                turns += 1
                if rep and self._run_sandbox(rep, libs)[0]:
                    sol, best_sol, ok_base = rep, rep, True
                    crit, adv = self._audit(row.instruction_prompt, sol)

            tests, res = "", (0, 0, 0, 0, "")
            if ok_base and turns < 4:
                tests = self._gen_tests(client, trace, row)
                turns += 1
                res = self._run_tests(sol, libs, tests)
                if res[0] == 0 and res[1] == 0 and res[2] == 0 and turns < 3:
                    tests = self._gen_tests(client, trace, row, prev_err=res[4])
                    turns += 1
                    res = self._run_tests(sol, libs, tests)

            best_sc = score(ok_base, res, crit, adv)
            cur_sol, cur_res, cur_crit, cur_adv, stalled = sol, res, crit, adv, False

            while ok_base and turns < 4:
                _, cr, asrt, _, report = cur_res
                if cr == 0 and asrt == 0 and not cur_crit:
                    break
                diag = report if (cr > 0 or asrt > 0) else "\n".join(cur_crit)
                cand = self._repair(client, trace, row, api_docs, cur_sol, diag, cur_crit, cur_adv, fresh=stalled)
                turns += 1
                if not cand or not self._run_sandbox(cand, libs)[0]:
                    stalled = True
                    continue
                c_crit, c_adv = self._audit(row.instruction_prompt, cand)
                c_res = self._run_tests(cand, libs, tests) if tests else (0, 0, 0, 0, "")
                c_sc = score(True, c_res, c_crit, c_adv)
                if c_sc > best_sc:
                    best_sol, best_sc = cand, c_sc
                    cur_sol, cur_res, cur_crit, cur_adv, stalled = cand, c_res, c_crit, c_adv, False
                else:
                    stalled = True

        trace.final_solution = best_sol
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace