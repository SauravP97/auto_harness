import re
import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
from auto_harness_with_tools import introspect_libs, parse_libs_field


_TEST_RUNNER_TAIL = r"""
import inspect as _ins, os as _os, sys as _sys, traceback as _tb, unittest as _ut
_p = _c = _a = _te = 0
_logs = []
_me = _os.path.realpath(__file__)

def _record(_name, _fn, _exc):
    global _c, _a, _te
    _fr = _tb.extract_tb(_exc.__traceback__)
    _in_sol = any(
        (_os.path.realpath(_x.filename) == _me and (_x.lineno or 0) <= __SOL_END__)
        or _x.name == __FN_NAME__
        for _x in _fr
    )
    if isinstance(_exc, AssertionError):
        _a += 1; _k = "ASSERT_FAIL"
    elif _in_sol:
        _c += 1; _k = "SOL_CRASH"
    else:
        _te += 1; _k = "TEST_ERR"
    if _k != "TEST_ERR":
        try:
            _src = _ins.getsource(_fn).strip()[:360]
        except Exception:
            _src = ""
        _tr = "".join(_tb.format_exception(type(_exc), _exc, _exc.__traceback__)[-4:])
        _logs.append(f"[{_k}] {_name}: {type(_exc).__name__}: {_exc}\n{_tr}Test:\n{_src}")

_cases = []
for _n, _obj in list(globals().items()):
    if _n.startswith("test_") and callable(_obj):
        _cases.append((_n, _obj, None))
    elif isinstance(_obj, type) and issubclass(_obj, _ut.TestCase) and _obj is not _ut.TestCase:
        for _m in dir(_obj):
            if _m.startswith("test_") and callable(getattr(_obj, _m)):
                _cases.append((f"{_n}.{_m}", getattr(_obj, _m), _obj))

for _name, _fn, _cls in _cases:
    _inst = None
    try:
        if _cls is not None:
            _inst = _cls()
            if hasattr(_inst, "setUp"): _inst.setUp()
            getattr(_inst, _fn.__name__)()
        else:
            _fn()
        _p += 1
    except Exception as _e:
        _record(_name, _fn, _e)
    finally:
        if _inst is not None and hasattr(_inst, "tearDown"):
            try: _inst.tearDown()
            except Exception: pass
        if "matplotlib.pyplot" in _sys.modules:
            _sys.modules["matplotlib.pyplot"].close("all")

print(f"__RES__ {_p} {_c} {_a} {_te}")
if _logs:
    print("\n---\n".join(_logs))
"""


class CompactIntrospectVerifyHarness(AgenticHarness):
    """Task-first drafting with compact API introspection, robust self-tests, and guarded 1-turn repair."""

    def _preamble(self, libs: list[str]) -> str:
        if any(lib in ("matplotlib", "seaborn") for lib in libs):
            return "import matplotlib\nmatplotlib.use('Agg')\n"
        return ""

    def _fn_name(self, prompt: str) -> str:
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", prompt, re.S)
        src = blocks[-1] if blocks else prompt
        m = re.search(r"^\s*def\s+(\w+)\s*\(", src, re.M)
        return m.group(1) if m else "task_func"

    def _tail(self, text: str, limit: int = 1600) -> str:
        text = (text or "").strip()
        return text[-limit:] if len(text) > limit else text

    def _check_base(self, code: str, libs: list[str]) -> tuple[bool, str]:
        return run_python_sandbox(f"{self._preamble(libs)}{code}", timeout_sec=10)

    def _draft(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, api_docs: str) -> str:
        api_sec = f"\nInstalled API signatures (reference):\n{api_docs}\n" if api_docs else ""
        prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "- Preserve exact starter imports, constants, helpers, and function signature.\n"
            "- Match exact requested return types, tuple structure, column names, plot labels/titles, and model layers.\n"
            "- Raise ONLY exceptions explicitly specified by the task (never silently coerce invalid values when an exception applies, and never invent unrequested TypeError/ValueError checks when none are specified).\n"
            "- Handle empty/degenerate inputs cleanly (empty lists/DataFrames/dicts, scalar-value dicts -> `[d]`, empty/all-stopword corpora) without swallowing bugs via broad `except Exception`.\n\n"
            f"{row.instruction_prompt}\n"
            f"{api_sec}\nReturn ONLY one ```python ... ``` block."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def _gen_tests(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, solution: str, fn_name: str) -> str:
        prompt = (
            f"Write 4-5 concise, independent Python test functions (`def test_*():`) to verify `{fn_name}` against the task below.\n"
            "Rules:\n"
            f"- Assume `{fn_name}` and starter constants are already defined; NEVER redefine `{fn_name}`.\n"
            "- Do NOT call tests at top level or call `unittest.main()`.\n"
            "- Test ONLY objective spec requirements:\n"
            "  1. Normal valid inputs checking exact return type, tuple arity, DataFrame shapes/columns, or plot artists.\n"
            "  2. Empty/boundary inputs (empty lists/dicts/DataFrames, flat scalar dicts, zero rows, empty/all-stopword corpora, categorical vs numeric data where relevant).\n"
            "  3. Explicitly specified exceptions ONLY (via try/except); NEVER invent unrequested exceptions or assert unspecified plot titles/exact random values.\n"
            "- Isolate filesystem I/O with `tempfile.TemporaryDirectory()` and mock network/SMTP/HTTP/socket/getpass/input with `unittest.mock.patch`.\n\n"
            f"Task:\n{row.instruction_prompt}\n\n"
            f"Candidate solution:\n```python\n{solution[:2600]}\n```\n\n"
            "Return ONLY one ```python ... ``` block with the `test_*` functions and their imports."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage, max_output_tokens=1800))

    def _run_tests(self, solution: str, libs: list[str], tests: str, fn_name: str) -> tuple[int, int, int, int, str]:
        if not tests or re.search(rf"^\s*def\s+{re.escape(fn_name)}\s*\(", tests, re.M):
            return 0, 0, 0, 1, ""
        sol_block = f"{self._preamble(libs)}{solution}\n"
        sol_end = sol_block.count("\n")
        clean = re.sub(r"^\s*unittest\.main\s*\(.*?\)\s*$", "pass", tests, flags=re.M)
        clean = re.sub(r"^\s*if\s+__name__\s*==\s*['\"]__main__['\"]\s*:[\s\S]*$", "", clean, flags=re.M)
        clean = re.sub(r"^\s*test_\w+\s*\(\s*\)\s*$", "", clean, flags=re.M)
        runner = _TEST_RUNNER_TAIL.replace("__SOL_END__", str(sol_end)).replace("__FN_NAME__", repr(fn_name))
        _, out = run_python_sandbox(f"{sol_block}\n{clean}\n{runner}", timeout_sec=10)
        m = re.search(r"__RES__\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", out or "")
        if not m:
            if "Timeout" in (out or ""):
                return 0, 1, 0, 0, self._tail(out)
            return 0, 0, 0, 1, ""
        p, c, a, te = (int(m.group(i)) for i in range(1, 5))
        return p, c, a, te, self._tail(out.split(m.group(0), 1)[-1])

    def _repair(self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, api_docs: str, solution: str, diag: str) -> str:
        api_sec = f"\nInstalled API signatures:\n{api_docs}\n" if api_docs else ""
        prompt = (
            "Fix the verified runtime, API, edge-case, or contract bug shown below and return the complete corrected Python solution.\n"
            "- Preserve exact starter imports, constants, and function signature.\n"
            "- Make a minimal, surgical fix aligned strictly with the task spec; ignore any test assertion demanding an unspecified detail.\n\n"
            f"Task:\n{row.instruction_prompt}\n"
            f"{api_sec}\nCurrent solution:\n```python\n{solution}\n```\n\n"
            f"Failure traceback:\n```\n{self._tail(diag)}\n```\n\n"
            "Return ONLY one ```python ... ``` block."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="CompactIntrospectVerifyHarness")
        libs = parse_libs_field(row.libs)
        fn_name = self._fn_name(row.instruction_prompt)
        try:
            api_docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()[:1200]
        except Exception:
            api_docs = ""

        turns = 0
        solution = self._draft(client, trace, row, api_docs)
        turns += 1

        if solution:
            ok_base, err_base = self._check_base(solution, libs)
            if not ok_base and turns < 4:
                rep = self._repair(client, trace, row, api_docs, solution, err_base)
                turns += 1
                if rep and self._check_base(rep, libs)[0]:
                    solution, ok_base = rep, True

            if ok_base and turns < 4:
                tests = self._gen_tests(client, trace, row, solution, fn_name)
                turns += 1
                p, c, a, _, report = self._run_tests(solution, libs, tests, fn_name)
                if (c > 0 or a > 0) and report and turns < 4:
                    rep = self._repair(client, trace, row, api_docs, solution, report)
                    turns += 1
                    if rep and self._check_base(rep, libs)[0]:
                        rp, rc, ra, _, _ = self._run_tests(rep, libs, tests, fn_name)
                        if (rc < c) or (rc == c and ra < a and rp >= p) or (rc == c and ra == a and rp > p):
                            solution = rep

        trace.final_solution = solution
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace