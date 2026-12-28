import re
import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
from auto_harness_with_tools import introspect_libs, parse_libs_field


class SurgicalIntrospectRepairHarness(AgenticHarness):
    """Compact API introspection, targeted crash/contract self-tests, and guarded 1-turn repair."""

    def _preamble(self, libs: list[str]) -> str:
        if any(lib in ("matplotlib", "seaborn") for lib in libs):
            return "import matplotlib\nmatplotlib.use('Agg')\n"
        return ""

    def _run_base(self, code: str, libs: list[str]) -> tuple[bool, str]:
        return run_python_sandbox(f"{self._preamble(libs)}{code}", timeout_sec=10)

    def _tail(self, text: str, limit: int = 1400) -> str:
        text = (text or "").strip()
        return text[-limit:] if len(text) > limit else text

    def _draft(
        self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, libs: list[str], api_docs: str
    ) -> str:
        api_sec = f"\nInstalled API signatures (reference):\n{api_docs}\n" if api_docs else ""
        prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "- Preserve exact starter imports, constants, helpers, and function signature, and use the imported libraries/parameters directly.\n"
            "- Keep I/O and library calls simple and idiomatic; only add explicit exception checks that are required by the task.\n"
            "- Safely handle empty/degenerate inputs (empty lists, empty DataFrames before plotting, empty dirs, or empty/all-stopword text corpora).\n"
            "- Return the exact object types, structures, and column names requested.\n"
            f"Libraries: {', '.join(libs) if libs else 'stdlib'}\n"
            f"{api_sec}\n{row.instruction_prompt}\n\n"
            "Return ONLY one ```python ... ``` block."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def _gen_tests(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow) -> str:
        prompt = (
            "Write 3-4 short, independent Python test functions (`def test_*():`) for the task below.\n"
            "Rules:\n"
            "- Assume the target function and starter constants are already defined; NEVER redefine `task_func`.\n"
            "- Do NOT call tests at top level or call `unittest.main()`.\n"
            "- Test ONLY objective requirements: (1) normal valid call runs without error and returns the right type/shape, "
            "(2) empty/boundary inputs (empty list/DataFrame/dir or all-stopword text if applicable) do not crash unexpectedly, "
            "(3) explicitly specified exceptions (if any) are raised via try/except.\n"
            "- Do NOT assert unspecified plot titles, exact random outputs, or arbitrary formatting.\n"
            "- Use `tempfile.TemporaryDirectory()` for files and `unittest.mock.patch` for network/SMTP/getpass/input.\n\n"
            f"Task:\n{row.instruction_prompt}\n\n"
            "Return ONLY one ```python ... ``` block."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage, max_output_tokens=1536))

    def _run_tests(self, solution: str, libs: list[str], tests: str) -> tuple[int, int, int, int, str]:
        if not tests or re.search(r"^\s*def\s+task_func\s*\(", tests, re.M):
            return 0, 0, 0, 1, ""
        sol_block = f"{self._preamble(libs)}{solution}\n"
        sol_end = sol_block.count("\n")
        clean_tests = re.sub(r"^\s*unittest\.main\s*\(.*?\)\s*$", "pass", tests, flags=re.M)
        runner = (
            "\nimport traceback as _tb\n"
            f"{clean_tests}\n"
            "_p, _c, _a, _te, _logs = 0, 0, 0, 0, []\n"
            "for _n, _fn in list(globals().items()):\n"
            "    if _n.startswith('test_') and callable(_fn):\n"
            "        try:\n"
            "            _fn(); _p += 1\n"
            "        except Exception as _e:\n"
            "            _fr = _tb.extract_tb(_e.__traceback__)\n"
            f"            _in_sol = any(_x.filename == __file__ and (_x.lineno or 0) <= {sol_end} for _x in _fr)\n"
            "            _is_a = isinstance(_e, AssertionError)\n"
            "            if _in_sol and not _is_a: _c += 1; _k = 'SOL_CRASH'\n"
            "            elif _is_a: _a += 1; _k = 'ASSERT'\n"
            "            else: _te += 1; _k = 'TEST_ERR'\n"
            "            if _k != 'TEST_ERR':\n"
            "                _t = ''.join(_tb.format_exception(type(_e), _e, _e.__traceback__)[-4:])\n"
            "                _logs.append(f'[{_k}] {_n}: {type(_e).__name__}: {_e}\\n{_t}')\n"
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

    def _repair(
        self,
        client: GemmaClient,
        trace: TaskTrace,
        row: DataSetRow,
        api_docs: str,
        solution: str,
        error_msg: str,
    ) -> str:
        api_sec = f"\nInstalled API signatures:\n{api_docs}\n" if api_docs else ""
        prompt = (
            "Fix the runtime or contract bug shown in the traceback below and return the complete, corrected Python solution.\n"
            "- Keep exact starter imports, constants, and function signature.\n"
            "- Make a minimal, surgical fix for the real API/edge-case/return-type bug; ignore any assertion demanding an unspecified detail.\n"
            f"{api_sec}\nTask:\n{row.instruction_prompt}\n\n"
            f"Current solution:\n```python\n{solution}\n```\n\n"
            f"Traceback:\n```\n{self._tail(error_msg)}\n```\n\n"
            "Return ONLY one ```python ... ``` block."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SurgicalIntrospectRepairHarness",
        )
        libs = parse_libs_field(row.libs)
        try:
            api_docs = (introspect_libs(row.libs, row.instruction_prompt) or "")[:1400]
        except Exception:
            api_docs = ""

        turns = 0
        solution = self._draft(client, trace, row, libs, api_docs)
        turns += 1

        if solution:
            ok_base, err_base = self._run_base(solution, libs)
            if not ok_base and turns < 4:
                rep = self._repair(client, trace, row, api_docs, solution, err_base)
                turns += 1
                if rep and self._run_base(rep, libs)[0]:
                    solution, ok_base = rep, True

            if ok_base and turns < 4:
                tests = self._gen_tests(client, trace, row)
                turns += 1
                p, c, a, te, report = self._run_tests(solution, libs, tests)
                needs_repair = (c > 0) or (a > 0 and te == 0)
                if needs_repair and report and turns < 4:
                    rep = self._repair(client, trace, row, api_docs, solution, report)
                    turns += 1
                    if rep and self._run_base(rep, libs)[0]:
                        rp, rc, ra, _, _ = self._run_tests(rep, libs, tests)
                        if (rc < c) or (rc == c and ra < a and rp >= p):
                            solution = rep

        trace.final_solution = solution
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace