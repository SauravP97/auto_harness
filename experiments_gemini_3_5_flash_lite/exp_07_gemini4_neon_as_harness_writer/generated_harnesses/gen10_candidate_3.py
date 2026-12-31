import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_MOCKS = {"MagicMock", "Mock", "AsyncMock", "NonCallableMock"}
_RUNNER = r'''
import os as _os, sys as _sys, tempfile as _tf, traceback as _tb, unittest as _ut
def _run_all():
    _orig = _os.getcwd()
    with _tf.TemporaryDirectory() as _d:
        _os.chdir(_d)
        try:
            _suite, _ldr = _ut.TestSuite(), _ut.TestLoader()
            for _v in list(globals().values()):
                if isinstance(_v, type) and issubclass(_v, _ut.TestCase) and _v is not _ut.TestCase:
                    _suite.addTests(_ldr.loadTestsFromTestCase(_v))
            _ran, _bad, _msgs = 0, 0, []
            if _suite.countTestCases() > 0:
                _res = _ut.TextTestRunner(stream=_sys.stderr, verbosity=1).run(_suite)
                _ran, _bad = _res.testsRun, len(_res.failures) + len(_res.errors)
                _msgs.extend(f"=== {_t} ===\n{_tr[-900:]}" for _t, _tr in (_res.failures + _res.errors)[:5])
            for _k, _f in list(globals().items()):
                if _k.startswith("test_") and callable(_f) and getattr(_f, "__module__", "__main__") == "__main__":
                    _ran += 1
                    try: _f()
                    except Exception: _bad += 1; _msgs.append(f"=== {_k} ===\n{_tb.format_exc()[-900:]}")
            if _ran == 0 or _bad > 0:
                _sys.stderr.write("\n".join(_msgs[:5]) + f"\nSUMMARY ran={_ran} bad={_bad or 1}\n")
                _sys.exit(1)
        finally:
            try:
                import matplotlib.pyplot as _plt; _plt.close("all")
            except Exception: pass
            _os.chdir(_orig)
_run_all()
'''


def _trunc(s: str, n: int) -> str:
    return s if not s or len(s) <= n else s[:n] + "\n...(truncated)"


def _is_main(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    xs = [node.test.left, *node.test.comparators]
    return any(isinstance(x, ast.Name) and x.id == "__name__" for x in xs) and any(
        isinstance(x, ast.Constant) and x.value == "__main__" for x in xs
    )


def _split_futs(code: str) -> tuple[list[str], str]:
    t = ast.parse(code)
    futs = [ast.unparse(n) for n in t.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    t.body = [n for n in t.body if not (isinstance(n, ast.ImportFrom) and n.module == "__future__") and not _is_main(n)]
    return futs, ast.unparse(t)


def _target_fn(prompt: str, code: str = "") -> str:
    m = re.findall(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", prompt or "", re.M)
    if m:
        return m[-1]
    try:
        fns = [n.name for n in ast.parse(code).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        return "task_func" if "task_func" in fns else (fns[-1] if fns else "task_func")
    except SyntaxError:
        return "task_func"


def _check_standalone(code: str, fn: str, prompt: str) -> tuple[bool, str]:
    try:
        t = ast.parse(code or "")
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    if not t.body:
        return False, "Empty solution."
    defs = {n.name for n in t.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    if fn and fn not in defs:
        return False, f"Missing top-level definition '{fn}'."
    if any(isinstance(n, ast.Name) and n.id in _MOCKS and n.id not in (prompt or "") for n in ast.walk(t)):
        return False, "Solution leaks mock artifacts."
    futs, body = _split_futs(code)
    head = "\n".join(dict.fromkeys(futs))
    return run_python_sandbox(f'{head}\nimport os as _h_os\n_h_os.environ.setdefault("MPLBACKEND", "Agg")\n{body}', 10)


def _sanitize_tests(code: str, fn: str) -> str:
    try:
        t = ast.parse(code or "")
    except SyntaxError:
        return ""
    bad_call = lambda n: isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and (
        (isinstance(n.value.func, ast.Attribute) and n.value.func.attr in ("main", "exit", "_exit"))
        or (isinstance(n.value.func, ast.Name) and n.value.func.id in ("main", "exit", "quit"))
    )
    t.body = [
        n for n in t.body if not _is_main(n) and not bad_call(n)
        and not (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn)
        and not (isinstance(n, ast.ImportFrom) and any(a.name == fn for a in n.names))
    ]
    nodes = list(ast.walk(t))
    if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "_exit" for n in nodes):
        return ""
    has_ref = any((isinstance(n, ast.Name) and n.id == fn) or (isinstance(n, ast.Attribute) and n.attr == fn) for n in nodes)
    has_test = any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in nodes)
    asserts = sum(
        isinstance(n, ast.Assert) or (isinstance(n, ast.Call) and (
            (isinstance(n.func, ast.Attribute) and (n.func.attr.startswith("assert") or n.func.attr == "fail"))
            or (isinstance(n.func, ast.Name) and n.func.id.startswith("assert"))
        )) for n in nodes
    )
    return ast.unparse(t) if (has_ref and has_test and asserts >= 2) else ""


def _run_tests(sol: str, tests: str) -> tuple[bool, str, tuple[int, int]]:
    f1, b1 = _split_futs(sol)
    f2, b2 = _split_futs(tests)
    head = "\n".join(dict.fromkeys(f1 + f2))
    script = f'{head}\nimport os as _h_os\n_h_os.environ.setdefault("MPLBACKEND", "Agg")\n{b1}\n{b2}\n{_RUNNER}'
    ok, out = run_python_sandbox(script, timeout_sec=15)
    m = re.findall(r"SUMMARY ran=(\d+) bad=(\d+)", out or "")
    return ok, out, ((1, -int(m[-1][1])) if (m and int(m[-1][0]) > 0) else (0, -999))


class WhiteBoxFalsifyRepairHarness(AgenticHarness):
    """Code-aware falsification testing with regression-guarded diagnostic repair."""

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="WhiteBoxFalsifyRepairHarness")
        docs = ""
        if parse_libs_field(row.libs):
            try:
                docs = _trunc((introspect_libs(row.libs, row.instruction_prompt) or "").strip(), 2000)
            except Exception:
                docs = ""
        api = f"\nInstalled API reference:\n{docs}\n" if docs else ""
        fn, calls = _target_fn(row.instruction_prompt), 0

        # Call 1: Concise spec-faithful initial draft
        p_draft = (
            "Write a complete, self-contained Python solution (all imports included).\n"
            "Preserve starter imports/constants/signature. Satisfy every literal requirement (exact return types, "
            "counts/bins/labels/keys, exact error strings, filtering rules, doctests). Avoid broad try/except "
            "masking distinct failures or rigid parsers on flexible inputs. Return ONLY one ```python ... ``` block.\n"
            f"{api}\nTask:\n{row.instruction_prompt}\n"
        )
        best = extract_python_code(client.generate(p_draft, usage=trace.usage))
        calls += 1
        fn = _target_fn(row.instruction_prompt, best)
        best_ok, s_err = _check_standalone(best, fn, row.instruction_prompt)

        if not best_ok and calls < 4:
            trace.error_history.append(f"[c1_standalone] {s_err[:400]}")
            p_sfix = (
                f"Fix the syntax/import/symbol error while satisfying the task. Return ONLY one ```python ... ``` block.\n"
                f"{api}\nTask:\n{row.instruction_prompt}\n\nSolution:\n```python\n{best}\n```\n\nError:\n```\n{_trunc(s_err, 1500)}\n```"
            )
            cand = extract_python_code(client.generate(p_sfix, usage=trace.usage))
            calls += 1
            cand_ok, c_err = _check_standalone(cand, fn, row.instruction_prompt)
            if cand_ok:
                best, best_ok = cand, True
            else:
                trace.error_history.append(f"[c2_standalone] {c_err[:400]}")

        # Call 2 (or 3): White-box falsification tests inspecting candidate against spec
        tests = ""
        if best_ok and calls < 4:
            p_test = (
                f"Act as a strict QA engineer. Inspect the Candidate Solution against the Task Specification "
                f"word-for-word to spot subtle bugs, then write 4-6 concise `def test_*()` functions (or a "
                f"`unittest.TestCase`) that falsify spec violations while passing on a correct implementation.\n"
                f"Probe: (1) doctests & exact return types/counts/bins/labels/keys, (2) exact error strings & "
                f"whether broad try/except masks distinct failures, (3) filtering/absent items/empty/edge inputs.\n"
                f"Derive expected values ONLY from the spec. Do NOT redefine/import `{fn}`, call `unittest.main()`, "
                f"or hit real networks (mock with `unittest.mock.patch`; use `TemporaryDirectory`). Assert ONLY "
                f"spec-justified behavior. Return ONLY one ```python ... ``` block.\n\n"
                f"Task Specification:\n{row.instruction_prompt}\n\nCandidate Solution:\n```python\n{best}\n```"
            )
            tests = _sanitize_tests(extract_python_code(client.generate(p_test, usage=trace.usage)), fn)
            calls += 1

        # Execution verification + regression-guarded diagnostic repair
        if best_ok and tests:
            passed, err, best_score = _run_tests(best, tests)
            cur_sol, cur_err = best, err
            while not passed and calls < 4:
                trace.error_history.append(f"[test_fail_c{calls}] {cur_err[:500]}")
                p_fix = (
                    "Tests failed on the solution. Re-read the Task Specification word-for-word.\n"
                    "Start with `VERDICT: FIX_SOLUTION` if the solution violates the spec (output full fixed code), "
                    "or `VERDICT: TEST_BUG` if the test assumes undocumented behavior (return original code unchanged).\n"
                    f"Never add Mock/MagicMock checks to the solution. Return verdict + one ```python ... ``` block.\n"
                    f"{api}\nTask:\n{row.instruction_prompt}\n\nSolution:\n```python\n{cur_sol}\n```\n\n"
                    f"Tests:\n```python\n{_trunc(tests, 2400)}\n```\n\nError:\n```\n{_trunc(cur_err, 1800)}\n```"
                )
                raw = client.generate(p_fix, usage=trace.usage)
                calls += 1
                m_v = re.search(r"VERDICT\s*:\s*(TEST_BUG|FIX_SOLUTION)\b", raw[:400].replace("*", ""), re.I)
                verdict = m_v.group(1).upper() if m_v else "FIX_SOLUTION"
                cand = extract_python_code(raw)
                if verdict == "TEST_BUG" and (not cand or cand.strip() == best.strip()):
                    break
                c_ok, cs_err = _check_standalone(cand, fn, row.instruction_prompt)
                if not c_ok:
                    cur_sol, cur_err = (cand if cand else best), cs_err
                    continue
                passed, cur_err, c_score = _run_tests(cand, tests)
                if passed or c_score > best_score:
                    best, best_score = cand, c_score
                if verdict == "TEST_BUG":
                    break
                cur_sol = cand

        trace.final_solution, trace.turns_used, trace.latency_sec = best, calls, round(time.time() - t0, 2)
        return trace