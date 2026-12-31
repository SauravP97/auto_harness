import ast
import difflib
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_RUNNER = r'''
import os as _ro, sys as _rs, tempfile as _rt, unittest as _ru
def _harness_run():
    ld, st = _ru.TestLoader(), _ru.TestSuite()
    for o in list(globals().values()):
        if isinstance(o, type) and issubclass(o, _ru.TestCase) and o is not _ru.TestCase:
            st.addTests(ld.loadTestsFromTestCase(o))
    if st.countTestCases() == 0:
        for n, f in list(globals().items()):
            if n.startswith("test_") and callable(f):
                st.addTest(_ru.FunctionTestCase(f))
    cwd = _ro.getcwd()
    with _rt.TemporaryDirectory() as td:
        _ro.chdir(td)
        try:
            r = _ru.TextTestRunner(stream=_rs.stderr, verbosity=1).run(st)
            bad = len(r.failures) + len(r.errors)
            for t, tb in (r.failures + r.errors)[:5]:
                _rs.stderr.write(f"=== {t} ===\n{tb[-900:]}\n")
            _rs.stderr.write(f"SUMMARY: ran={r.testsRun} bad={bad}\n")
            if r.testsRun == 0 or bad > 0:
                _rs.exit(1)
        finally:
            try:
                import matplotlib.pyplot as _rp
                _rp.close("all")
            except Exception:
                pass
            _ro.chdir(cwd)
_harness_run()
'''


def _func_name(prompt: str, sol: str = "") -> str:
    m = re.findall(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", prompt, flags=re.M)
    if m:
        return m[-1]
    try:
        fns = [n.name for n in ast.parse(sol).body if isinstance(n, ast.FunctionDef)]
        return "task_func" if "task_func" in fns else (fns[-1] if fns else "task_func")
    except SyntaxError:
        return "task_func"


def _clean_code(code: str, fn: str = "", is_test: bool = False) -> tuple[list[str], str] | None:
    if not code or not code.strip():
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    futures, kept = [], []
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module == "__future__":
            futures.append(ast.unparse(n))
        elif (isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and len(n.test.ops) == 1
              and isinstance(n.test.ops[0], ast.Eq) and "__name__" in ast.unparse(n.test)
              and "__main__" in ast.unparse(n.test)):
            continue
        elif is_test and (
            (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn)
            or (isinstance(n, ast.ImportFrom) and any(a.name == fn for a in n.names))
            or (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and (
                (isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "main")
                or (isinstance(n.value.func, ast.Name) and n.value.func.id == "main")))
        ):
            continue
        else:
            kept.append(n)
    tree.body = kept
    return futures, ast.unparse(tree)


def _run_sandbox(sol: str, tests: str = "", fn: str = "", timeout: int = 12) -> tuple[bool, int, int, str]:
    c_sol = _clean_code(sol)
    if c_sol is None:
        return False, 0, 999, "SyntaxError: invalid Python solution"
    futures, body = list(c_sol[0]), c_sol[1]
    if tests:
        c_tst = _clean_code(tests, fn, is_test=True)
        if c_tst is None or fn not in c_tst[1] or "test_" not in c_tst[1]:
            return False, 0, 999, "Invalid test suite"
        futures.extend(c_tst[0])
        body = f"{body}\n{c_tst[1]}\n{_RUNNER}"
    header = "\n".join(dict.fromkeys(futures))
    script = f'{header}\nimport os as _ho\n_ho.environ.setdefault("MPLBACKEND", "Agg")\n{body}'
    ok, out = run_python_sandbox(script, timeout_sec=timeout)
    if not tests:
        return ok, int(ok), 0 if ok else 1, out
    m = re.findall(r"SUMMARY:\s*ran=(\d+)\s+bad=(\d+)", out or "")
    ran, bad = (int(m[-1][0]), int(m[-1][1])) if m else (0, 999)
    if ok:
        return True, max(ran, 1), 0, out
    return False, ran, bad if ran > 0 else 999, out


def _rank(res: tuple[bool, int, int, str]) -> tuple[int, int, int]:
    ok, ran, bad, _ = res
    return (2, ran, 0) if ok else ((1, -bad, ran) if ran > 0 else (0, 0, 0))


class CritiqueDifferentialHarness(AgenticHarness):
    """Clause-by-clause adversarial critique with differential test selection and verified repair."""

    def _api_block(self, row: DataSetRow) -> str:
        if not parse_libs_field(row.libs):
            return ""
        try:
            docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
            return f"\nInstalled library APIs:\n{docs[:2200]}\n" if docs else ""
        except Exception:
            return ""

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0, calls = time.time(), 0
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="CritiqueDifferentialHarness")
        api = self._api_block(row)

        # Call 1: Initial spec-grounded solution draft (S1)
        raw1 = client.generate(
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Keep exact starter imports, constants, and function signature. Satisfy every explicit requirement: "
            "return types, exact strings/labels/columns/parameters, edge cases, exceptions, and doctests.\n"
            f"Return ONLY one ```python ... ``` block.\n{api}\nTask:\n{row.instruction_prompt}\n",
            usage=trace.usage,
        )
        calls += 1
        s1 = extract_python_code(raw1)
        fn = _func_name(row.instruction_prompt, s1)
        s1_ok, _, _, s1_err = _run_sandbox(s1, timeout=10)
        if not s1_ok:
            trace.error_history.append(f"[s1_standalone] {s1_err[:400]}")

        # Call 2: Adversarial clause-by-clause specification critique -> revised candidate (S2)
        err_note = f"\nCandidate failed standalone execution:\n{s1_err[:1200]}\n" if not s1_ok else ""
        raw2 = client.generate(
            "Act as a strict code reviewer auditing the candidate solution clause-by-clause against the specification.\n"
            "Check specifically for:\n"
            "1. Exact return types, values, error/output strings, labels, columns, and plot/math parameters.\n"
            "2. Exception scope & None safety (never let broad `except Exception` hide parsing/attribute errors; check subprocess return codes).\n"
            "3. Input parsing & edge cases (date/string formats, timezones, empty inputs, items absent from input).\n"
            "4. Starter import usage and installed library API compatibility.\n"
            "If the solution is completely faithful and runnable, start with `STATUS: OK`.\n"
            "Otherwise start with `STATUS: REVISED`, briefly list concrete bug(s), and return the complete fixed solution in one ```python ... ``` block.\n"
            f"{api}{err_note}\nTask:\n{row.instruction_prompt}\n\nCandidate Solution:\n```python\n{s1}\n```\n",
            usage=trace.usage,
        )
        calls += 1
        s2, s2_ok = "", False
        head2 = "\n".join((raw2 or "").splitlines()[:4]).upper()
        if not ("STATUS: OK" in head2 and s1_ok):
            cand2 = extract_python_code(raw2)
            if cand2 and cand2.strip() != s1.strip():
                s2_ok, _, _, s2_err = _run_sandbox(cand2, timeout=10)
                if s2_ok:
                    s2 = cand2
                else:
                    trace.error_history.append(f"[s2_standalone] {s2_err[:400]}")

        if not s1_ok and not s2_ok:
            raw3 = client.generate(
                "Fix the syntax/import error in the solution below while satisfying the specification.\n"
                f"Return ONLY one ```python ... ``` block.\n{api}\nTask:\n{row.instruction_prompt}\n\n"
                f"Solution:\n```python\n{s1}\n```\nError:\n{s1_err[:1200]}\n",
                usage=trace.usage,
            )
            calls += 1
            cand3 = extract_python_code(raw3)
            s1_ok, _, _, _ = _run_sandbox(cand3, timeout=10)
            s1 = cand3 if (s1_ok or _clean_code(cand3)) else s1

        best_sol = s2 if s2_ok else s1
        # Call 3: Differential / specification test suite executed on all valid candidates
        if (s1_ok or s2_ok) and calls < 4:
            diff_blk = ""
            if s1_ok and s2_ok:
                dl = list(difflib.unified_diff(s1.splitlines(), s2.splitlines(), fromfile="S1", tofile="S2", lineterm=""))
                if dl:
                    diff_blk = (
                        "\nTwo candidates differ below. Include tests that discriminate between S1 and S2 "
                        "based ONLY on the specification:\n```diff\n" + "\n".join(dl[:70]) + "\n```\n"
                    )
            raw_t = client.generate(
                f"Write a concise `unittest.TestCase` suite (4-6 `test_*` methods) verifying `{fn}` strictly against the spec.\n"
                f"- `{fn}` is already in global scope; do NOT import/redefine `{fn}` or call `unittest.main()`.\n"
                "- Test normal/doctest cases, exact return types/values/labels, edge cases (empty/missing items, formats), and error branches.\n"
                "- Mock external/network calls with `unittest.mock.patch`; use `tempfile.TemporaryDirectory()` for files.\n"
                "- Assert ONLY explicitly stated or directly implied requirements.\n"
                f"Return ONLY one ```python ... ``` block.\n{diff_blk}\nTask:\n{row.instruction_prompt}\n",
                usage=trace.usage,
            )
            calls += 1
            tests = extract_python_code(raw_t)
            r1 = _run_sandbox(s1, tests, fn, timeout=15) if s1_ok else (False, 0, 999, "")
            r2 = _run_sandbox(s2, tests, fn, timeout=15) if s2_ok else (False, 0, 999, "")
            if s1_ok and s2_ok:
                best_sol, best_res = (s2, r2) if _rank(r2) >= _rank(r1) else (s1, r1)
            else:
                best_sol, best_res = (s2, r2) if s2_ok else (s1, r1)

            # Call 4: Verified repair only if best candidate failed valid tests
            if not best_res[0] and best_res[1] > 0 and calls < 4:
                trace.error_history.append(f"[test_fail] {best_res[3][:500]}")
                raw4 = client.generate(
                    "Tests failed on the current solution. Re-read the specification word-for-word and inspect the traceback.\n"
                    "- If the solution has a bug, crash, API mismatch, or missed requirement, start with `VERDICT: FIX_SOLUTION` and output the fixed solution.\n"
                    "- If the solution strictly matches the spec and the failure is purely a test bug, start with `VERDICT: TEST_BUG` and return the solution unchanged.\n"
                    f"Format: VERDICT line, brief reason, then one ```python ... ``` block.\n{api}\n"
                    f"Task:\n{row.instruction_prompt}\n\nCurrent Solution:\n```python\n{best_sol}\n```\n\n"
                    f"Tests:\n```python\n{tests[:2400]}\n```\n\nTraceback:\n```\n{best_res[3][:1800]}\n```\n",
                    usage=trace.usage,
                )
                calls += 1
                s3 = extract_python_code(raw4)
                if s3 and "TEST_BUG" not in "\n".join((raw4 or "").splitlines()[:4]).upper():
                    if _run_sandbox(s3, timeout=10)[0]:
                        r3 = _run_sandbox(s3, tests, fn, timeout=15)
                        if _rank(r3) > _rank(best_res):
                            best_sol = s3

        trace.final_solution = best_sol
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace