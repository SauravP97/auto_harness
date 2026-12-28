import ast
import re
import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
from auto_harness_with_tools import introspect_libs, parse_libs_field


class ContractVerifyRepairHarness(AgenticHarness):
    """Spec-first contract verification, static auditing, and error-specific repair."""

    def _preamble(self, libs: list[str]) -> str:
        if any(lib in ("matplotlib", "seaborn") for lib in libs):
            return "import matplotlib\nmatplotlib.use('Agg')\n"
        return ""

    def _run_sandbox(self, code: str, libs: list[str], timeout_sec: int = 10) -> tuple[bool, str]:
        return run_python_sandbox(f"{self._preamble(libs)}{code}", timeout_sec=timeout_sec)

    def _tail(self, text: str, limit: int = 1800) -> str:
        text = (text or "").strip()
        return text[-limit:] if len(text) > limit else text

    def _has_spec_exceptions(self, prompt: str) -> bool:
        return bool(re.search(r"\b(raise|raises|exception|error)\b", prompt, re.I))

    def _audit(self, prompt: str, code: str) -> tuple[list[str], list[str]]:
        crit, adv = [], []
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return [f"SyntaxError: {e}"], []

        blocks = re.findall(r"```(?:python)?\n(.*?)```", prompt, re.S)
        starter = blocks[-1] if blocks else ""
        fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "task_func"), None)
        if fn is None:
            crit.append("Missing `def task_func(...)` definition.")
            return crit, adv

        sig_m = re.search(r"def\s+task_func\s*\(([^)]*)\)", starter)
        if sig_m:
            expected_args = [
                a.split("=")[0].split(":")[0].strip().lstrip("*")
                for a in sig_m.group(1).split(",") if a.strip()
            ]
            actual_args = [a.arg for a in fn.args.args]
            if expected_args and actual_args[:len(expected_args)] != expected_args:
                crit.append(f"Signature mismatch: expected params {expected_args}, got {actual_args}.")

        if not self._has_spec_exceptions(prompt):
            for node in ast.walk(fn):
                if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                    name = getattr(node.exc.func, "id", "")
                    if name in ("TypeError", "ValueError"):
                        crit.append(
                            f"Spec specifies no exceptions, but solution raises {name}; "
                            "remove unrequested strict type/value guards that may reject valid inputs."
                        )
                        break

        used_names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        for line in starter.splitlines():
            m = re.match(r"\s*from\s+\S+\s+import\s+(.+)", line)
            if m:
                for item in m.group(1).split(","):
                    alias = item.strip().split(" as ")[-1].strip()
                    if alias.isidentifier() and alias not in used_names:
                        adv.append(f"Starter import `{alias}` is unused in task_func.")
        return crit, adv

    def _classify_error(self, err: str) -> tuple[str, str]:
        if any(k in err for k in ("SyntaxError", "IndentationError", "ImportError", "ModuleNotFoundError", "NameError")):
            return "SYNTAX_OR_IMPORT", "Fix syntax, missing imports, or undefined names while preserving starter code."
        if any(k in err for k in ("Timeout", "TimeoutError")):
            return "TIMEOUT", "Avoid blocking I/O or infinite loops; use starter library APIs cleanly."
        if any(k in err for k in ("AttributeError", "TypeError")):
            return "API_OR_TYPE_MISMATCH", "Check installed API signatures, avoid deprecated kwargs, and handle mocked/varied input types."
        if any(k in err for k in ("KeyError", "IndexError", "ValueError", "RuntimeError", "ZeroDivisionError")):
            return "EDGE_CASE_CRASH", "Handle empty inputs/DataFrames, missing indices/freqs, categorical data, and empty corpora safely."
        return "CONTRACT_ASSERTION", "Align exact return types, shapes, plot artists, file outputs, and required exceptions with the spec."

    def _run_tests(self, solution: str, libs: list[str], tests: str) -> tuple[int, int, int, str]:
        if not tests or "def task_func(" in tests:
            return 0, 0, 0, ""
        sol_block = f"{self._preamble(libs)}{solution}\n"
        sol_end = sol_block.count("\n")
        runner = (
            f"\n{tests}\n"
            "import traceback as _tb\n"
            "_p, _f, _sf, _logs = 0, 0, 0, []\n"
            "for _n, _fn in list(globals().items()):\n"
            "    if _n.startswith('test_') and callable(_fn):\n"
            "        try:\n"
            "            _fn()\n"
            "            _p += 1\n"
            "        except Exception as _e:\n"
            "            _f += 1\n"
            "            _fr = _tb.extract_tb(_e.__traceback__)\n"
            f"            _in_sol = any(_x.filename == __file__ and (_x.lineno or 0) <= {sol_end} for _x in _fr)\n"
            "            _is_a = isinstance(_e, AssertionError)\n"
            "            if _in_sol or _is_a:\n"
            "                _sf += 1\n"
            "            _k = 'SOL_ERR' if _in_sol else ('ASSERT' if _is_a else 'TEST_ERR')\n"
            "            _t = ''.join(_tb.format_exception(type(_e), _e, _e.__traceback__)[-3:])\n"
            "            _logs.append(f'[{_k}] {_n}: {type(_e).__name__}: {_e}\\n{_t}')\n"
            "print(f'__SUMMARY__ {_p} {_f} {_sf}')\n"
            "if _logs:\n"
            "    print('\\n'.join(_logs))\n"
        )
        ok, out = run_python_sandbox(sol_block + runner, timeout_sec=10)
        m = re.search(r"__SUMMARY__\s+(\d+)\s+(\d+)\s+(\d+)", out or "")
        if not m:
            if "Timeout" in (out or ""):
                return 0, 1, 1, self._tail(out)
            return 0, 0, 0, ""
        p, f, sf = int(m.group(1)), int(m.group(2)), int(m.group(3))
        report = out.split(m.group(0), 1)[-1].strip()
        return p, f, sf, self._tail(report)

    def _draft(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, libs: list[str], api_docs: str) -> str:
        exc_rule = (
            "Raise the exact exceptions explicitly specified in the task under those exact conditions."
            if self._has_spec_exceptions(row.instruction_prompt)
            else "The task specifies NO exceptions: do NOT add strict isinstance/TypeError/ValueError guards that could reject valid caller inputs."
        )
        api_sec = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Guidelines:\n"
            "- Keep exact starter imports, constants, helper functions, and `task_func` signature.\n"
            "- Pay close attention to starter imports and every parameter: they indicate expected types, libraries, and behavior.\n"
            f"- {exc_rule}\n"
            "- Handle degenerate/edge cases gracefully (empty inputs/DataFrames, None vs [], all-filtered text, categorical vs numeric columns, RangeIndex vs DatetimeIndex).\n"
            "- Return the exact object types, tuple structure, column names, and plot artists specified.\n"
            f"Libraries: {', '.join(libs) if libs else 'stdlib'}\n"
            f"{api_sec}\nTask:\n{row.instruction_prompt}\n\n"
            "Return ONLY one ```python ... ``` block."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def _gen_tests(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow) -> str:
        prompt = (
            "Write 5 concise, independent Python self-test functions (`def test_*():`) from the specification below.\n"
            "Rules:\n"
            "- Assume `task_func` and starter constants are ALREADY in scope; NEVER redefine `task_func`.\n"
            "- Do NOT call tests at top level and do NOT use `unittest.main()`.\n"
            "- Focus strictly on objective spec contracts (do NOT assert unspecified plot titles, arbitrary filenames, or exact random values):\n"
            "  1. Normal valid input(s) verifying exact return types, tuple arity, DataFrame shapes/columns, or plot artists (`ax.lines`/`ax.patches`/`ax.collections`).\n"
            "  2. Empty / boundary inputs (`[]`, `{}`, `''`, empty DataFrame, `None` vs `[]`, single/zero items, all-stopword text if NLP).\n"
            "  3. Input-variety edge cases (non-default parameters, categorical vs numeric data, RangeIndex vs DatetimeIndex if pandas/time-series).\n"
            "  4. ONLY exceptions explicitly stated in the spec (via try/except).\n"
            "- Use `tempfile.TemporaryDirectory()` for files and `unittest.mock.patch` for network/SMTP/socket/getpass/input.\n\n"
            f"Task specification:\n{row.instruction_prompt}\n\n"
            "Return ONLY one ```python ... ``` block containing the `test_*` functions and their imports."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage, max_output_tokens=2048))

    def _repair(
        self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, api_docs: str,
        solution: str, diag: str, crit: list[str], adv: list[str]
    ) -> str:
        cat, hint = self._classify_error(diag)
        notes = "\n".join(f"- {w}" for w in (crit + adv))
        notes_sec = f"\nStatic audit notes:\n{notes}\n" if notes else ""
        api_sec = f"\nInstalled API reference:\n{api_docs[:2000]}\n" if api_docs else ""
        prompt = (
            f"Repair the candidate Python solution. Diagnosed category: {cat}.\n"
            f"Repair focus: {hint}\n"
            "- Preserve exact starter imports, constants, and `task_func` signature.\n"
            "- Fix genuine spec/API/edge-case/return-type bugs; ignore any test assertion demanding an unspecified arbitrary detail.\n"
            f"{api_sec}{notes_sec}\nTask specification:\n{row.instruction_prompt}\n\n"
            f"Current solution:\n```python\n{solution}\n```\n\n"
            f"Observed failure diagnostics:\n```\n{self._tail(diag)}\n```\n\n"
            "Return ONLY one ```python ... ``` block with the complete fixed solution."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="ContractVerifyRepairHarness")
        libs = parse_libs_field(row.libs)
        try:
            api_docs = (introspect_libs(row.libs, row.instruction_prompt) or "")[:2800]
        except Exception:
            api_docs = ""

        turns = 0
        solution = self._draft(client, trace, row, libs, api_docs)
        turns += 1

        if solution:
            ok_base, err_base = self._run_sandbox(solution, libs)
            crit, adv = self._audit(row.instruction_prompt, solution)
            if not ok_base and turns < 4:
                rep = self._repair(client, trace, row, api_docs, solution, err_base, crit, adv)
                turns += 1
                if rep:
                    ok_rep, _ = self._run_sandbox(rep, libs)
                    if ok_rep:
                        solution, ok_base = rep, True
                        crit, adv = self._audit(row.instruction_prompt, solution)

            tests = ""
            if ok_base and turns < 4:
                tests = self._gen_tests(client, trace, row)
                turns += 1

            p, f, sf, report = self._run_tests(solution, libs, tests) if (ok_base and tests) else (0, 0, 0, "")
            while ok_base and turns < 4 and (sf > 0 or crit):
                diag = report if sf > 0 else "\n".join(crit)
                rep = self._repair(client, trace, row, api_docs, solution, diag, crit, adv)
                turns += 1
                if not rep or not self._run_sandbox(rep, libs)[0]:
                    break
                rcrit, radv = self._audit(row.instruction_prompt, rep)
                rp, rf, rsf, rreport = self._run_tests(rep, libs, tests) if tests else (0, 0, 0, "")
                improved = (
                    (rsf < sf and rp >= p)
                    or (rsf == sf and rp > p)
                    or (rsf == 0 and sf == 0 and len(rcrit) < len(crit) and rp >= p)
                )
                if improved:
                    solution, p, f, sf, report, crit, adv = rep, rp, rf, rsf, rreport, rcrit, radv
                    if sf == 0 and not crit:
                        break
                else:
                    break

        trace.final_solution = solution
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace