import ast
import re
import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
from auto_harness_with_tools import introspect_libs, parse_libs_field


class DualVerifyRepairHarness(AgenticHarness):
    """Dual complementary drafting with compact API introspection, discriminative testing, and guarded repair."""

    def _preamble(self, libs: list[str]) -> str:
        return "import matplotlib\nmatplotlib.use('Agg')\n" if any(
            lib in ("matplotlib", "seaborn") for lib in libs
        ) else ""

    def _run_base(self, code: str, libs: list[str]) -> tuple[bool, str]:
        return run_python_sandbox(f"{self._preamble(libs)}{code}", timeout_sec=10)

    def _tail(self, text: str, limit: int = 1600) -> str:
        text = (text or "").strip()
        return text[-limit:] if len(text) > limit else text

    def _starter_sig(self, prompt: str) -> tuple[str, list[str]]:
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", prompt, re.S)
        starter = blocks[-1] if blocks else prompt
        m = re.search(r"^(def\s+(\w+)\s*\([^)]*\).*?):", starter, re.M | re.S)
        if not m:
            return "task_func", []
        try:
            fn = ast.parse(f"{m.group(1)}:\n    pass").body[0]
            args = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]
            return m.group(2), args
        except SyntaxError:
            return m.group(2), []

    def _static_check(self, code: str, fn_name: str, exp_args: list[str]) -> list[str]:
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return [f"SyntaxError: {e}"]
        fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
        if fn is None:
            return [f"Missing `def {fn_name}(...)` definition."]
        got_args = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]
        if exp_args and got_args[:len(exp_args)] != exp_args:
            return [f"Signature mismatch: expected {exp_args}, got {got_args}."]
        return []

    def _draft_primary(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, api_docs: str) -> str:
        api_sec = f"\nInstalled API reference (optional):\n{api_docs}\n" if api_docs else ""
        prompt = (
            "Write a complete, clean, self-contained Python solution (with all imports) for the task below.\n"
            "- Preserve exact starter imports, constants, helpers, and function signature.\n"
            "- Follow the specification literally: return exact requested types/structures/columns and raise exact specified exceptions (do not silently coerce invalid inputs).\n"
            "- Avoid broad `except Exception` blocks that hide real errors.\n\n"
            f"{row.instruction_prompt}\n"
            f"{api_sec}\nReturn ONLY one ```python ... ``` block."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def _draft_edge_aware(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, libs: list[str], api_docs: str) -> str:
        api_sec = f"\nInstalled API reference:\n{api_docs}\n" if api_docs else ""
        prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below, paying special attention to contract and edge-case details.\n"
            "- Preserve exact starter imports, constants, helpers, and function signature; use starter imports directly as intended.\n"
            "- Match exact exception types required by the spec (e.g., builtin `ConnectionError` vs `requests.HTTPError`; reject `bool` when checking `int`/`float`; do not silently swap invalid ranges or coerce invalid strings when an exception applies; do not invent unrequested ValueError/TypeError guards if the spec specifies no exceptions).\n"
            "- Handle genuine boundary inputs cleanly: empty lists/DataFrames/dirs, empty/all-stopword corpora before fitting models, flat scalar-value dicts when building DataFrames (`[dict]`), and non-numeric vs numeric columns.\n"
            "- Use idiomatic library/plot calls (e.g., `ax.plot` for curves/lines, exact labels/titles/return types/tuple arity).\n"
            f"Libraries: {', '.join(libs) if libs else 'stdlib'}\n\n"
            f"{row.instruction_prompt}\n"
            f"{api_sec}\nReturn ONLY one ```python ... ``` block."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def _gen_tests(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, cands: list[str], fn_name: str) -> str:
        if len(cands) >= 2 and cands[0].strip() != cands[1].strip():
            cand_sec = (
                f"\nCandidate A:\n```python\n{cands[0][:2400]}\n```\n\n"
                f"Candidate B:\n```python\n{cands[1][:2400]}\n```\n"
                "Include tests targeting meaningful behavioral differences between Candidate A and Candidate B where the spec dictates one outcome.\n"
            )
        else:
            cand_sec = f"\nCandidate solution:\n```python\n{cands[0][:2400]}\n```\n" if cands else ""
        prompt = (
            "Write 5 concise, independent Python test functions (`def test_*():`) to verify the specification below.\n"
            "Rules:\n"
            f"- Assume `{fn_name}` and starter constants are already in scope; NEVER redefine `{fn_name}`.\n"
            "- Do NOT call tests at top level or call `unittest.main()`.\n"
            "- Test ONLY objective spec requirements:\n"
            "  1. Normal valid inputs verifying exact return types, tuple arity, DataFrame shapes/columns, or plot artists.\n"
            "  2. Boundary/degenerate inputs (empty lists/dicts/DataFrames, scalar-value dicts, empty/all-stopword NLP corpora, categorical vs numeric data).\n"
            "  3. ONLY exceptions explicitly stated in the spec (via try/except).\n"
            "- NEVER invent unspecified requirements (do not assert arbitrary plot titles not in the spec or exact unseeded random values).\n"
            "- Use `tempfile.TemporaryDirectory()` for files and `unittest.mock.patch` for network/SMTP/requests/socket/getpass/input/subprocess.\n\n"
            f"Task specification:\n{row.instruction_prompt}\n"
            f"{cand_sec}\nReturn ONLY one ```python ... ``` block containing the `test_*` functions and their imports."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage, max_output_tokens=2048))

    def _run_tests(self, solution: str, libs: list[str], tests: str, fn_name: str) -> tuple[int, int, int, int, str]:
        if not tests or re.search(rf"^\s*def\s+{re.escape(fn_name)}\s*\(", tests, re.M):
            return 0, 0, 0, 1, ""
        sol_block = f"{self._preamble(libs)}{solution}\n"
        sol_end = sol_block.count("\n")
        clean = re.sub(r"^\s*unittest\.main\s*\(.*?\)\s*$", "pass", tests, flags=re.M)
        clean = re.sub(r"^\s*test_\w+\s*\(\s*\)\s*$", "", clean, flags=re.M)
        runner = (
            "\nimport sys as _sys, traceback as _tb\n"
            f"{clean}\n"
            "_p = _c = _a = _te = 0\n_logs = []\n"
            "for _n, _fn in list(globals().items()):\n"
            "    if _n.startswith('test_') and callable(_fn):\n"
            "        try:\n"
            "            _fn(); _p += 1\n"
            "        except Exception as _e:\n"
            "            _fr = _tb.extract_tb(_e.__traceback__)\n"
            f"            _in_sol = any(_x.filename == __file__ and (_x.lineno or 0) <= {sol_end} for _x in _fr)\n"
            "            _is_a = isinstance(_e, AssertionError)\n"
            "            if _in_sol and not _is_a: _c += 1; _k = 'SOL_CRASH'\n"
            "            elif _is_a: _a += 1; _k = 'CONTRACT_FAIL'\n"
            "            else: _te += 1; _k = 'TEST_BUG'\n"
            "            if _k != 'TEST_BUG':\n"
            "                _t = ''.join(_tb.format_exception(type(_e), _e, _e.__traceback__)[-4:])\n"
            "                _logs.append(f'[{_k}] {_n}: {type(_e).__name__}: {_e}\\n{_t}')\n"
            "        finally:\n"
            "            if 'matplotlib.pyplot' in _sys.modules:\n"
            "                _sys.modules['matplotlib.pyplot'].close('all')\n"
            "print(f'__RES__ {_p} {_c} {_a} {_te}')\n"
            "if _logs: print('\\n'.join(_logs))\n"
        )
        _, out = run_python_sandbox(sol_block + runner, timeout_sec=10)
        m = re.search(r"__RES__\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", out or "")
        if not m:
            if "Timeout" in (out or ""):
                return 0, 1, 0, 0, self._tail(out)
            return 0, 0, 0, 1, ""
        p, c, a, te = (int(m.group(i)) for i in range(1, 5))
        return p, c, a, te, self._tail(out.split(m.group(0), 1)[-1])

    def _repair(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, api_docs: str, solution: str, diag: str) -> str:
        api_sec = f"\nInstalled API reference:\n{api_docs}\n" if api_docs else ""
        prompt = (
            "Fix the verified runtime, API, edge-case, or contract bug shown below and return the complete corrected Python solution.\n"
            "- Preserve exact starter imports, constants, and function signature.\n"
            "- Make a surgical fix aligned strictly with the task specification; ignore any test assertion demanding an unspecified detail.\n\n"
            f"Task specification:\n{row.instruction_prompt}\n"
            f"{api_sec}\nCurrent solution:\n```python\n{solution}\n```\n\n"
            f"Failure diagnostics:\n```\n{self._tail(diag)}\n```\n\n"
            "Return ONLY one ```python ... ``` block."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="DualVerifyRepairHarness")
        libs = parse_libs_field(row.libs)
        fn_name, exp_args = self._starter_sig(row.instruction_prompt)
        try:
            api_docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()[:1200]
        except Exception:
            api_docs = ""

        turns = 0
        cand_a = self._draft_primary(client, trace, row, api_docs)
        turns += 1
        cand_b = self._draft_edge_aware(client, trace, row, libs, api_docs) if turns < 4 else ""
        turns += 1 if cand_b or turns < 4 else 0

        raw_cands = [c for c in (cand_a, cand_b) if c]
        if not raw_cands:
            trace.final_solution = ""
            trace.turns_used = turns
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        meta = []
        for idx, code in enumerate(raw_cands):
            ok_b, err_b = self._run_base(code, libs)
            s_err = self._static_check(code, fn_name, exp_args)
            meta.append({"code": code, "ok": ok_b, "err": err_b, "s_err": s_err, "idx": idx})

        valid = [m["code"] for m in meta if m["ok"]]
        tests = ""
        if valid and turns < 4:
            tests = self._gen_tests(client, trace, row, valid, fn_name)
            turns += 1

        def evaluate(item: dict) -> tuple[tuple, tuple[int, int, int, int, str]]:
            res = self._run_tests(item["code"], libs, tests, fn_name) if (item["ok"] and tests) else (0, 0, 0, 0, "")
            p, c, a, _, _ = res
            score = (1 if item["ok"] else 0, -len(item["s_err"]), -c, -a, p, -item["idx"])
            return score, res

        scored = [(evaluate(m), m) for m in meta]
        (best_sc, best_res), best = max(scored, key=lambda x: x[0][0])
        _, bc, ba, bte, brep = best_res
        needs_repair = (not best["ok"]) or bool(best["s_err"]) or (bc > 0) or (ba > 0 and bte == 0)

        if needs_repair and turns < 4:
            diag = brep if (bc > 0 or ba > 0) else (best["err"] if not best["ok"] else "\n".join(best["s_err"]))
            rep = self._repair(client, trace, row, api_docs, best["code"], diag)
            turns += 1
            if rep:
                ok_r, err_r = self._run_base(rep, libs)
                s_r = self._static_check(rep, fn_name, exp_args)
                rep_item = {"code": rep, "ok": ok_r, "err": err_r, "s_err": s_r, "idx": -1}
                rep_sc, _ = evaluate(rep_item)
                if rep_sc[:-1] > best_sc[:-1]:
                    best = rep_item

        trace.final_solution = best["code"]
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace