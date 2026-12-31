import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_MOCKS = {"MagicMock", "Mock", "AsyncMock", "NonCallableMock"}

_RUNNER = r'''
import os as _o, sys as _s, tempfile as _tf, traceback as _tb, unittest as _ut
def _harness_run():
    _ld, _su = _ut.TestLoader(), _ut.TestSuite()
    for _v in list(globals().values()):
        if isinstance(_v, type) and issubclass(_v, _ut.TestCase) and _v is not _ut.TestCase:
            _su.addTests(_ld.loadTestsFromTestCase(_v))
    _cwd = _o.getcwd()
    with _tf.TemporaryDirectory() as _d:
        _o.chdir(_d)
        try:
            if _su.countTestCases() > 0:
                _r = _ut.TextTestRunner(stream=_s.stderr, verbosity=1).run(_su)
                _f, _e = len(_r.failures), len(_r.errors)
                if _r.testsRun == 0 or not _r.wasSuccessful():
                    for _t, _tr in (_r.failures + _r.errors)[:4]:
                        _s.stderr.write(f"=== {_t} ===\n{_tr[-900:]}\n")
                    _s.stderr.write(f"TEST_SUMMARY: ran={_r.testsRun} failed={_f} errors={_e}\n")
                    _s.exit(1)
            else:
                _fns = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
                if not _fns:
                    _s.stderr.write("TEST_SUMMARY: ran=0 failed=0 errors=1\n")
                    _s.exit(1)
                _bad = []
                for _k, _fn in _fns:
                    try:
                        _fn()
                    except Exception:
                        _bad.append(f"=== {_k} ===\n{_tb.format_exc()[-900:]}")
                if _bad:
                    _s.stderr.write("\n".join(_bad[:4]) + f"\nTEST_SUMMARY: ran={len(_fns)} failed={len(_bad)} errors=0\n")
                    _s.exit(1)
        finally:
            try:
                import matplotlib.pyplot as _p
                _p.close("all")
            except Exception:
                pass
            _o.chdir(_cwd)
_harness_run()
'''


def _prep_code(code: str) -> tuple[list[str], str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], code
    lines, futures = code.splitlines(), []
    for node in tree.body:
        is_fut = isinstance(node, ast.ImportFrom) and node.module == "__future__"
        is_main = isinstance(node, ast.If) and "__name__" in ast.unparse(node.test) and "__main__" in ast.unparse(node.test)
        if is_fut or is_main:
            s, e = node.lineno - 1, getattr(node, "end_lineno", node.lineno)
            if is_fut:
                futures.append("\n".join(lines[s:e]))
            for i in range(s, min(e, len(lines))):
                lines[i] = ""
    return futures, "\n".join(lines)


def _target_func(prompt: str, sol: str = "") -> str:
    hits = re.findall(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", prompt or "", flags=re.M)
    if hits:
        return hits[-1]
    try:
        fns = [n.name for n in ast.parse(sol).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        return "task_func" if "task_func" in fns else (fns[-1] if fns else "task_func")
    except SyntaxError:
        return "task_func"


def _sanitize_tests(code: str, func: str) -> str:
    try:
        tree = ast.parse(code)
        body = []
        for n in tree.body:
            if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test) and "__main__" in ast.unparse(n.test):
                continue
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func:
                continue
            if isinstance(n, ast.ImportFrom) and any(a.name == func for a in n.names):
                continue
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
                cal = ast.unparse(n.value.func)
                if cal.endswith((".main", ".exit", "._exit")) or cal in {"main", "exit", "quit"}:
                    continue
            body.append(n)
        tree.body = body
        cleaned = ast.unparse(tree)
    except Exception:
        return ""
    has_test = bool(re.search(r"\bdef\s+test_\w+\s*\(", cleaned))
    has_assert = bool(re.search(r"\bassert\b|\.assert\w*\(|\.fail\(", cleaned))
    return cleaned if (has_test and has_assert and func in cleaned and "_exit(" not in cleaned) else ""


def _score(err: str) -> tuple[int, int, int, int]:
    m = re.findall(r"TEST_SUMMARY:\s*ran=(\d+)\s+failed=(\d+)\s+errors=(\d+)", err or "")
    if m:
        ran, failed, errors = (int(x) for x in m[-1])
        if ran > 0:
            return (1, -(failed + errors), -errors, max(0, ran - failed - errors))
    return (0, -999999, -999999, 0)


def _verdict(raw: str) -> str:
    for line in [l.strip() for l in (raw or "").splitlines() if l.strip()][:12]:
        m = re.search(r"VERDICT\s*:\s*(TEST_BUG|FIX_SOLUTION)\b", line.replace("*", "").replace("#", ""), flags=re.I)
        if m:
            return m.group(1).upper()
    return "FIX_SOLUTION"


class AdaptiveEdgeVerifyHarness(AgenticHarness):
    """Adaptive two-stage verification: spends spare budget on complementary edge-case testing with strict regression gating."""

    MAX_CALLS = 4

    def _api_docs(self, row: DataSetRow) -> str:
        if not parse_libs_field(row.libs):
            return ""
        try:
            return (introspect_libs(row.libs, row.instruction_prompt) or "").strip()[:1800]
        except Exception:
            return ""

    def _check_standalone(self, code: str, func: str, prompt: str) -> tuple[bool, str]:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"
        if not any(
            (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == func)
            or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == func for t in n.targets))
            for n in tree.body
        ):
            return False, f"Missing top-level definition '{func}'."
        if any(isinstance(n, ast.Name) and n.id in _MOCKS and n.id not in (prompt or "") for n in ast.walk(tree)):
            return False, "Solution leaks mock artifacts not present in the specification."
        futs, body = _prep_code(code)
        script = "\n".join(list(dict.fromkeys(futs)) + ['import os as _ho; _ho.environ.setdefault("MPLBACKEND", "Agg")', body])
        return run_python_sandbox(script, timeout_sec=10)

    def _run_tests(self, sol: str, tests: str) -> tuple[bool, str]:
        sf, sb = _prep_code(sol)
        tf, tb = _prep_code(tests)
        parts = list(dict.fromkeys(sf + tf)) + ['import os as _ho; _ho.environ.setdefault("MPLBACKEND", "Agg")', sb, tb, _RUNNER]
        return run_python_sandbox("\n".join(parts), timeout_sec=15)

    def _draft_prompt(self, spec: str, api: str) -> str:
        api_sec = f"\nInstalled library API reference:\n{api}\n" if api else ""
        return (
            "Write a complete, self-contained Python solution (with all required imports) for the task below.\n"
            "Follow every requirement literally: keep exact starter imports, constants, and function signature; "
            "match exact return types, labels/keys/messages, filtering semantics, exceptions, and doctest examples; "
            "handle boundary cases and flexible input formats cleanly without adding unrequested transformations or "
            "overly rigid checks on external/mocked objects.\n"
            "Return ONLY one complete ```python ... ``` code block.\n\n"
            f"Task:\n{spec}\n{api_sec}"
        )

    def _test_prompt(self, spec: str, func: str, existing: str = "") -> str:
        if existing:
            focus = (
                f"Write a complementary `unittest.TestCase` for `{func}` testing subtle specification contracts "
                "and edge cases NOT already covered by the existing tests:\n"
                "- Error/failure paths and exact required return strings, error messages, or exception types.\n"
                "- Boundary/empty inputs, items absent from input data, and allowed input format variations.\n"
                "- Exact filtering, column/label/key names, plot elements/counts, and realistic minimal mocks.\n"
            )
            extra = f"\nExisting Tests (do not duplicate):\n```python\n{existing[:2200]}\n```\n"
        else:
            focus = (
                f"Write a concise `unittest.TestCase` (3-5 `test_*` methods) verifying `{func}` against ONLY the spec: "
                "normal cases (including prompt examples), return types/shapes/names, boundary cases, and stated exceptions.\n"
            )
            extra = ""
        return (
            f"{focus}"
            f"Assume `{func}` is in globals; do NOT import/redefine it or call `unittest.main()`. "
            "Mock network/external calls minimally, use `tempfile.TemporaryDirectory()` for files, and assert ONLY "
            "requirements stated or directly implied by the spec (no undocumented defaults or unseeded random values).\n"
            "Return ONLY one ```python ... ``` code block.\n\n"
            f"Task Specification:\n{spec}\n{extra}"
        )

    def _repair_prompt(self, spec: str, api: str, sol: str, err: str, tests: str = "") -> str:
        api_sec = f"\nInstalled library API reference:\n{api}\n" if api else ""
        if not tests:
            return (
                "Fix the syntax, symbol, or import error in the solution while strictly satisfying the spec.\n"
                "Return ONLY one complete ```python ... ``` code block.\n\n"
                f"Task Specification:\n{spec}\n{api_sec}\nCurrent Solution:\n```python\n{sol}\n```\n\nError:\n```\n{err[:1600]}\n```\n"
            )
        return (
            "An independent test suite failed against the current solution. Re-read the specification carefully:\n"
            "- If the solution has a genuine bug, crash, API mismatch, unhandled edge case, missed requirement, or "
            "overly rigid check on mocked/external objects, start with `VERDICT: FIX_SOLUTION` and output the full fixed solution.\n"
            "- If the solution matches the specification and only the test is buggy/over-specified, start with "
            "`VERDICT: TEST_BUG` and return the original solution unchanged.\n"
            "Never add mock checks (`Mock`/`MagicMock`) to the solution. Format:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n```python\n<complete solution>\n```\n\n"
            f"Task Specification:\n{spec}\n{api_sec}\nCurrent Solution:\n```python\n{sol}\n```\n\n"
            f"Tests:\n```python\n{tests[:2400]}\n```\n\nError:\n```\n{err[:1800]}\n```\n"
        )

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="AdaptiveEdgeVerifyHarness")
        api = self._api_docs(row)
        calls = 0

        raw = client.generate(self._draft_prompt(row.instruction_prompt, api), usage=trace.usage)
        calls += 1
        best = extract_python_code(raw)
        func = _target_func(row.instruction_prompt, best)
        ok, err = self._check_standalone(best, func, row.instruction_prompt)

        if not ok and calls < self.MAX_CALLS:
            trace.error_history.append(f"[c1_standalone] {err[:400]}")
            cand = extract_python_code(client.generate(self._repair_prompt(row.instruction_prompt, api, best, err), usage=trace.usage))
            calls += 1
            c_ok, c_err = self._check_standalone(cand, func, row.instruction_prompt)
            if c_ok:
                best, ok = cand, True
            else:
                trace.error_history.append(f"[c2_standalone] {c_err[:400]}")

        suite1 = ""
        if ok and calls < self.MAX_CALLS:
            raw_t1 = client.generate(self._test_prompt(row.instruction_prompt, func), usage=trace.usage)
            calls += 1
            suite1 = _sanitize_tests(extract_python_code(raw_t1), func)

        if ok and suite1:
            ok1, err1 = self._run_tests(best, suite1)
            if not ok1:
                trace.error_history.append(f"[s1_fail] {err1[:500]}")
                best_sc, cur, cur_err = _score(err1), best, err1
                while calls < self.MAX_CALLS:
                    rep = client.generate(self._repair_prompt(row.instruction_prompt, api, cur, cur_err, suite1), usage=trace.usage)
                    calls += 1
                    v, cand = _verdict(rep), extract_python_code(rep)
                    if v == "TEST_BUG" and (not cand.strip() or cand.strip() == best.strip()):
                        break
                    c_ok, c_err = self._check_standalone(cand, func, row.instruction_prompt)
                    if not c_ok:
                        cur, cur_err = best, c_err
                        continue
                    p1, e1 = self._run_tests(cand, suite1)
                    if p1:
                        best = cand
                        break
                    if _score(e1) > best_sc:
                        best, best_sc = cand, _score(e1)
                    if v == "TEST_BUG":
                        break
                    cur, cur_err = cand, e1
            elif calls <= self.MAX_CALLS - 2:
                raw_t2 = client.generate(self._test_prompt(row.instruction_prompt, func, existing=suite1), usage=trace.usage)
                calls += 1
                suite2 = _sanitize_tests(extract_python_code(raw_t2), func)
                if suite2:
                    ok2, err2 = self._run_tests(best, suite2)
                    if not ok2 and calls < self.MAX_CALLS:
                        trace.error_history.append(f"[s2_fail] {err2[:500]}")
                        rep = client.generate(self._repair_prompt(row.instruction_prompt, api, best, err2, suite2), usage=trace.usage)
                        calls += 1
                        v, cand = _verdict(rep), extract_python_code(rep)
                        if cand.strip() and cand.strip() != best.strip():
                            c_ok, _ = self._check_standalone(cand, func, row.instruction_prompt)
                            if c_ok and self._run_tests(cand, suite1)[0]:
                                p2, e2 = self._run_tests(cand, suite2)
                                if p2 or (v == "FIX_SOLUTION" and _score(e2) > _score(err2)):
                                    best = cand

        trace.final_solution = best
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace