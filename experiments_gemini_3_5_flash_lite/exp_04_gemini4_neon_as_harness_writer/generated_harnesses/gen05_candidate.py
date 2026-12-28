import ast
import re
import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
from auto_harness_with_tools import introspect_libs, parse_libs_field


class AdversarialContractHarness(AgenticHarness):
    """API-aware drafting, solution-aware adversarial contract/edge-case testing, and error-specific repair."""

    def _preamble(self, libs: list[str]) -> str:
        if any(lib in ("matplotlib", "seaborn") for lib in libs):
            return "import matplotlib\nmatplotlib.use('Agg')\n"
        return ""

    def _run_base(self, code: str, libs: list[str]) -> tuple[bool, str]:
        return run_python_sandbox(f"{self._preamble(libs)}{code}", timeout_sec=10)

    def _tail(self, text: str, limit: int = 1800) -> str:
        text = (text or "").strip()
        return text[-limit:] if len(text) > limit else text

    def _audit(self, prompt: str, code: str) -> tuple[list[str], list[str]]:
        crit, adv = [], []
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return [f"SyntaxError: {e}"], []

        fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "task_func"), None)
        if fn is None:
            return ["Missing `def task_func(...)` definition."], []

        sig_m = re.search(r"def\s+task_func\s*\(([^)]*)\)", prompt, re.S)
        if sig_m:
            exp = [a.split("=")[0].split(":")[0].strip().lstrip("*") for a in sig_m.group(1).split(",") if a.strip()]
            got = [a.arg for a in fn.args.args]
            if exp and got[:len(exp)] != exp:
                crit.append(f"Signature mismatch: expected params {exp}, got {got}.")

        used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        starter = prompt.split("starting with:", 1)[-1] if "starting with:" in prompt else ""
        for line in starter.splitlines():
            m = re.match(r"\s*(?:from\s+\S+\s+import\s+(.+)|import\s+(.+))", line)
            if m:
                raw = m.group(1) or m.group(2)
                for item in raw.split(","):
                    alias = item.strip().split(" as ")[-1].split(".")[0].strip()
                    if alias.isidentifier() and alias not in used:
                        adv.append(f"Starter import `{alias}` is unused in task_func (verify if required by spec).")

        for node in ast.walk(fn):
            if isinstance(node, ast.ExceptHandler):
                tname = getattr(node.type, "id", None) if node.type else "bare"
                if tname in ("bare", "Exception"):
                    adv.append("Broad `except Exception` in task_func may silently swallow real runtime/contract bugs.")
                    break
        return crit, adv

    def _classify(self, diag: str) -> tuple[str, str]:
        if any(k in diag for k in ("SyntaxError", "IndentationError", "ImportError", "ModuleNotFoundError", "NameError")):
            return "SYNTAX_IMPORT", "Fix syntax, imports, or undefined names while preserving starter definitions."
        if any(k in diag for k in ("Timeout", "TimeoutError")):
            return "TIMEOUT", "Remove blocking I/O (e.g., unmocked input(), live sockets) or infinite loops."
        if any(k in diag for k in ("AttributeError", "TypeError")):
            return "API_TYPE", "Match installed library API signatures, parameter types, and handle bool/str/dtype checks accurately."
        if any(k in diag for k in ("KeyError", "IndexError", "ValueError", "RuntimeError", "ZeroDivisionError")):
            return "EDGE_CRASH", "Handle empty/degenerate inputs, scalar-value dicts, missing indices/columns, or empty corpora cleanly without swallowing errors."
        return "CONTRACT_MISMATCH", "Align exact return type, shape, columns, plot artists/labels/titles, model layers, or required exceptions with the spec."

    def _draft(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, libs: list[str], api_docs: str) -> str:
        api_sec = f"\nInstalled API signatures (reference):\n{api_docs}\n" if api_docs else ""
        prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "- Preserve exact starter imports, constants, helpers, and `task_func` signature; inspect every starter import as a clue to expected functionality.\n"
            "- Follow every explicit spec requirement literally: exact return types/tuple arity, column names, plot artist types/titles/labels/legends, model architecture/layer count, and explicitly specified exceptions.\n"
            "- Do NOT use broad `try/except Exception` blocks that silently hide bugs, and do NOT silently coerce/swap invalid inputs when the spec expects an exception.\n"
            "- Handle genuine edge cases cleanly: empty inputs/DataFrames (avoid drawing non-empty artists for empty data; guard empty vocab/corpora before model fitting), scalar-value dicts when building DataFrames (`[dict]`), categorical vs numeric columns in plots, and `bool` checks when validating numeric values.\n"
            f"Libraries: {', '.join(libs) if libs else 'stdlib'}\n"
            f"{api_sec}\n{row.instruction_prompt}\n\n"
            "Return ONLY one ```python ... ``` block."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def _gen_tests(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, solution: str, adv: list[str]) -> str:
        notes = "\n".join(f"- {w}" for w in adv)
        notes_sec = f"\nPotential smells spotted statically:\n{notes}\n" if notes else ""
        prompt = (
            "Act as an adversarial QA engineer. Inspect the task specification and candidate solution below, then write 5-6 concise, independent Python test functions (`def test_*():`) designed to catch REAL bugs.\n"
            "Rules:\n"
            "- Assume `task_func` and starter constants are already defined; NEVER redefine `task_func`.\n"
            "- Do NOT call tests at top level or call `unittest.main()`.\n"
            "- Probe ALL relevant failure categories:\n"
            "  1. Exact contract & return-type/value assertions: return type, tuple length, DataFrame shape/columns/values, plot artist counts (`ax.lines`, `ax.patches`, `ax.collections`), titles/labels explicitly mentioned in the spec, model layer/weight counts.\n"
            "  2. Degenerate & boundary inputs: empty lists/dicts/strings/DataFrames, zero rows/counts (verify empty plot artists when empty), flat scalar-value dicts (e.g. `{'a': 1, 'b': '2'}` -> shape `(1, 2)` not `(0, 0)`), empty/all-stopword NLP corpora, sampling bounds.\n"
            "  3. Input-variety edge cases: non-default parameters, categorical vs numeric DataFrame columns, `DatetimeIndex` or alternate valid column/date formats, `bool` vs `int`/`float` validation.\n"
            "  4. Every exception explicitly required by the spec (and invalid ranges/types/missing files/non-numeric strings) via `try/except`.\n"
            "  5. File/network I/O safely isolated via `tempfile.TemporaryDirectory()` and `unittest.mock.patch` (mock `smtplib`, `socket`, `requests`, `getpass`, `input`).\n"
            "- NEVER assert unspecified random numbers, arbitrary plot titles not in the spec, or invented requirements.\n"
            f"{notes_sec}\nTask specification:\n{row.instruction_prompt}\n\n"
            f"Candidate solution to test:\n```python\n{solution}\n```\n\n"
            "Return ONLY one ```python ... ``` block with the `test_*` functions and their imports."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage, max_output_tokens=2048))

    def _run_tests(self, solution: str, libs: list[str], tests: str) -> tuple[int, int, int, int, str]:
        if not tests or re.search(r"^\s*def\s+task_func\s*\(", tests, re.M):
            return 0, 0, 0, 1, ""
        sol_block = f"{self._preamble(libs)}{solution}\n"
        sol_end = sol_block.count("\n")
        clean = re.sub(r"^\s*unittest\.main\s*\(.*?\)\s*$", "pass", tests, flags=re.M)
        clean = re.sub(r"^\s*test_\w+\s*\(\s*\)\s*$", "", clean, flags=re.M)
        runner = (
            "\nimport inspect as _ins, sys as _sys, traceback as _tb\n"
            f"{clean}\n"
            "_p = _c = _a = _te = 0\n"
            "_logs = []\n"
            "for _n, _fn in list(globals().items()):\n"
            "    if _n.startswith('test_') and callable(_fn):\n"
            "        try:\n"
            "            _fn()\n"
            "            _p += 1\n"
            "        except Exception as _e:\n"
            "            _fr = _tb.extract_tb(_e.__traceback__)\n"
            f"            _in_sol = any(_x.filename == __file__ and (_x.lineno or 0) <= {sol_end} for _x in _fr)\n"
            "            _is_a = isinstance(_e, AssertionError)\n"
            "            if _in_sol and not _is_a:\n"
            "                _c += 1; _k = 'SOL_CRASH'\n"
            "            elif _is_a:\n"
            "                _a += 1; _k = 'CONTRACT_FAIL'\n"
            "            else:\n"
            "                _te += 1; _k = 'TEST_BUG'\n"
            "            if _k != 'TEST_BUG':\n"
            "                try: _src = _ins.getsource(_fn).strip()\n"
            "                except Exception: _src = ''\n"
            "                _t = ''.join(_tb.format_exception(type(_e), _e, _e.__traceback__)[-4:])\n"
            "                _logs.append(f'[{_k}] {_n}: {type(_e).__name__}: {_e}\\n{_t}Test code:\\n{_src[:420]}')\n"
            "        finally:\n"
            "            if 'matplotlib.pyplot' in _sys.modules:\n"
            "                _sys.modules['matplotlib.pyplot'].close('all')\n"
            "print(f'__RES__ {_p} {_c} {_a} {_te}')\n"
            "if _logs: print('\\n---\\n'.join(_logs))\n"
        )
        _, out = run_python_sandbox(sol_block + runner, timeout_sec=10)
        m = re.search(r"__RES__\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", out or "")
        if not m:
            if "Timeout" in (out or ""):
                return 0, 1, 0, 0, self._tail(out)
            return 0, 0, 0, 1, ""
        p, c, a, te = (int(m.group(i)) for i in range(1, 5))
        return p, c, a, te, self._tail(out.split(m.group(0), 1)[-1])

    def _repair(
        self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, api_docs: str,
        solution: str, diag: str, crit: list[str], adv: list[str]
    ) -> str:
        cat, hint = self._classify(diag)
        notes = "\n".join(f"- {w}" for w in (crit + adv))
        notes_sec = f"\nStatic audit notes:\n{notes}\n" if notes else ""
        api_sec = f"\nInstalled API signatures:\n{api_docs}\n" if api_docs else ""
        prompt = (
            f"Repair the Python solution below. Error category: {cat}.\n"
            f"Focus: {hint}\n"
            "- Preserve exact starter imports, constants, and `task_func` signature.\n"
            "- Fix genuine runtime, API, edge-case, return-type, or spec-contract bugs; ignore any test assertion demanding an unspecified detail.\n"
            f"{api_sec}{notes_sec}\nTask specification:\n{row.instruction_prompt}\n\n"
            f"Current solution:\n```python\n{solution}\n```\n\n"
            f"Failure diagnostics:\n```\n{self._tail(diag)}\n```\n\n"
            "Return ONLY one ```python ... ``` block with the complete fixed solution."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="AdversarialContractHarness")
        libs = parse_libs_field(row.libs)
        try:
            api_docs = (introspect_libs(row.libs, row.instruction_prompt) or "")[:1800]
        except Exception:
            api_docs = ""

        turns = 0
        solution = self._draft(client, trace, row, libs, api_docs)
        turns += 1

        if solution:
            ok_base, err_base = self._run_base(solution, libs)
            crit, adv = self._audit(row.instruction_prompt, solution)
            if not ok_base and turns < 4:
                rep = self._repair(client, trace, row, api_docs, solution, err_base, crit, adv)
                turns += 1
                if rep and self._run_base(rep, libs)[0]:
                    solution, ok_base = rep, True
                    crit, adv = self._audit(row.instruction_prompt, solution)

            tests = ""
            if ok_base and turns < 4:
                tests = self._gen_tests(client, trace, row, solution, adv)
                turns += 1

            p, c, a, te, report = self._run_tests(solution, libs, tests) if (ok_base and tests) else (0, 0, 0, 0, "")
            while ok_base and turns < 4 and ((c > 0) or (a > 0) or crit):
                diag = report if (c > 0 or a > 0) else "\n".join(crit)
                if not diag:
                    break
                rep = self._repair(client, trace, row, api_docs, solution, diag, crit, adv)
                turns += 1
                if not rep or not self._run_base(rep, libs)[0]:
                    break
                rcrit, radv = self._audit(row.instruction_prompt, rep)
                rp, rc, ra, rte, rreport = self._run_tests(rep, libs, tests) if tests else (0, 0, 0, 0, "")
                improved = (
                    (rc < c)
                    or (rc == c and ra < a and rp >= p)
                    or (rc == c and ra == a and rp > p)
                    or (rc == 0 and ra == 0 and len(rcrit) < len(crit) and rp >= p)
                )
                if improved:
                    solution, p, c, a, te, report, crit, adv = rep, rp, rc, ra, rte, rreport, rcrit, radv
                    if c == 0 and a == 0 and not crit:
                        break
                else:
                    break

        trace.final_solution = solution
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace