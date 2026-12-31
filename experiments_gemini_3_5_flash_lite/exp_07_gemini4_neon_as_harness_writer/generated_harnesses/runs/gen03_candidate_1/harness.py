import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_RUNNER = r'''
import os as _o, sys as _s, tempfile as _tf, unittest as _ut
def _run():
    _ld, _su = _ut.TestLoader(), _ut.TestSuite()
    for _v in list(globals().values()):
        if isinstance(_v, type) and issubclass(_v, _ut.TestCase) and _v is not _ut.TestCase:
            _su.addTests(_ld.loadTestsFromTestCase(_v))
    if not _su.countTestCases():
        for _k, _v in list(globals().items()):
            if _k.startswith("test_") and callable(_v):
                _su.addTest(_ut.FunctionTestCase(_v))
    _cwd = _o.getcwd()
    with _tf.TemporaryDirectory() as _d:
        _o.chdir(_d)
        try:
            _r = _ut.TextTestRunner(stream=_s.stderr, verbosity=1).run(_su)
            if _r.testsRun == 0 or not _r.wasSuccessful():
                for _t, _e in (_r.failures + _r.errors)[:4]:
                    _s.stderr.write(f"=== {_t} ===\n{_e[-900:]}\n")
                _s.stderr.write(f"SCORE: {_r.testsRun} {len(_r.failures)} {len(_r.errors)}\n")
                _s.exit(1)
        finally:
            try:
                import matplotlib.pyplot as _plt
                _plt.close("all")
            except Exception:
                pass
            _o.chdir(_cwd)
_run()
'''


def _is_main(n: ast.stmt) -> bool:
    if not (isinstance(n, ast.If) and isinstance(n.test, ast.Compare)):
        return False
    if len(n.test.ops) != 1 or not isinstance(n.test.ops[0], ast.Eq) or len(n.test.comparators) != 1:
        return False
    a, b = n.test.left, n.test.comparators[0]
    pair = (
        (isinstance(a, ast.Name) and a.id == "__name__", isinstance(b, ast.Constant) and b.value == "__main__"),
        (isinstance(b, ast.Name) and b.id == "__name__", isinstance(a, ast.Constant) and a.value == "__main__"),
    )
    return any(x and y for x, y in pair)


def _prep(code: str) -> tuple[list[str], str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], code
    lines, futs = code.splitlines(), []
    for n in tree.body:
        s, e = n.lineno - 1, min(getattr(n, "end_lineno", n.lineno), len(lines))
        if isinstance(n, ast.ImportFrom) and n.module == "__future__":
            futs.append("\n".join(lines[s:e]))
            lines[s:e] = [""] * (e - s)
        elif _is_main(n):
            lines[s:e] = [""] * (e - s)
    return futs, "\n".join(lines)


def _target_func(prompt: str, code: str = "") -> str:
    m = re.findall(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", prompt or "", re.M)
    if m:
        return m[-1]
    try:
        fns = [n.name for n in ast.parse(code).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        return "task_func" if "task_func" in fns else (fns[-1] if fns else "task_func")
    except SyntaxError:
        return "task_func"


def _build_script(sol: str, tests: str = "") -> str:
    sf, sb = _prep(sol)
    tf, tb = _prep(tests) if tests else ([], "")
    parts = list(dict.fromkeys(sf + tf)) + ['import os as _o; _o.environ.setdefault("MPLBACKEND", "Agg")', sb]
    return "\n".join(parts + ([tb, _RUNNER] if tests else []))


def _check_standalone(code: str, fn: str, prompt: str) -> tuple[bool, str]:
    if not code or not code.strip():
        return False, "Empty code"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    defs = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    defs |= {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    if fn and fn not in defs:
        return False, f"Missing top-level definition '{fn}'"
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in {"MagicMock", "Mock", "AsyncMock"} and n.id not in (prompt or ""):
            return False, f"Leaked mock artifact '{n.id}'"
    return run_python_sandbox(_build_script(code), timeout_sec=10)


def _sanitize_tests(code: str, fn: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    body = []
    for n in tree.body:
        if _is_main(n) or (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn):
            continue
        if isinstance(n, ast.ImportFrom) and any(a.name == fn for a in n.names):
            continue
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
            f = n.value.func
            if (isinstance(f, ast.Attribute) and f.attr in ("main", "exit", "_exit")) or (
                isinstance(f, ast.Name) and f.id in ("main", "exit", "quit")
            ):
                continue
        body.append(n)
    tree.body = body
    refs = tests = asserts = 0
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "_exit":
            return ""
        if (isinstance(n, ast.Name) and n.id == fn) or (isinstance(n, ast.Attribute) and n.attr == fn):
            refs += 1
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"):
            tests += 1
        if isinstance(n, ast.Assert) or (
            isinstance(n, ast.Call)
            and (
                (isinstance(n.func, ast.Attribute) and (n.func.attr.startswith("assert") or n.func.attr == "fail"))
                or (isinstance(n.func, ast.Name) and n.func.id.startswith("assert"))
            )
        ):
            asserts += 1
    return ast.unparse(tree) if (refs and tests and asserts >= 2) else ""


def _score(err: str) -> tuple[int, int, int, int]:
    m = re.findall(r"SCORE:\s*(\d+)\s+(\d+)\s+(\d+)", err or "")
    if m:
        r, f, e = map(int, m[-1])
        if r > 0:
            return (1, -(f + e), -e, max(0, r - f - e))
    return (0, -9999, -9999, 0)


def _verdict(raw: str) -> str:
    for line in (raw or "").splitlines()[:10]:
        m = re.search(r"VERDICT\s*:\s*(TEST_BUG|FIX_SOLUTION)\b", line.replace("*", ""), re.I)
        if m:
            return m.group(1).upper()
    return "FIX_SOLUTION"


class AdversarialSpecAuditHarness(AgenticHarness):
    """Solution-aware adversarial spec auditing with grounded executable verification and guarded repair."""

    def _draft_prompt(self, prompt: str, docs: str) -> str:
        api = f"\nInstalled API reference:\n{docs}\n" if docs else ""
        return (
            "Write a complete, self-contained Python solution keeping the exact starter imports, constants, and signature.\n"
            "Requirements:\n"
            "1. Follow every explicit spec detail literally: return types, exact strings/error messages, labels, doctests, "
            "filtering semantics (do not include absent/zero-count items unless requested), and library defaults "
            "(do not hardcode unrequested parameters such as plot bin counts).\n"
            "2. Handle broad input formats flexibly (e.g., date/time parsing beyond strict ISO unless fixed by spec).\n"
            "3. Keep try/except narrowly scoped to the failing operation; avoid undocumented attribute checks "
            "(like status_code) on external/mocked objects unless explicitly required.\n"
            f"Return ONLY one ```python ... ``` code block.{api}\nTask:\n{prompt}\n"
        )

    def _audit_test_prompt(self, prompt: str, sol: str, fn: str) -> str:
        return (
            f"Adversarially audit the candidate solution for `{fn}` word-for-word against the specification, "
            "then write a concise `unittest.TestCase` (4-6 `test_*` methods) verifying normal behavior, doctests, "
            "boundary/error paths, and any suspected bugs you find.\n"
            "Specifically inspect the solution for:\n"
            "- Wrong/missing exact strings, error messages, return types, labels, or hardcoded unrequested defaults.\n"
            "- Absent/zero-count items wrongly included, fragile date/string parsing, or missed non-zero exit/error paths.\n"
            "- Overly broad try/except blocks or rigid attribute checks that break on minimal `MagicMock` network mocks.\n"
            f"Rules: Assert ONLY requirements justified by the spec/starter code. Assume `{fn}` is in globals "
            "(do not redefine/import it or call `unittest.main()`). Mock network calls minimally; use `tempfile.TemporaryDirectory()`.\n"
            "Briefly note suspected flaws, then return ONE ```python ... ``` block.\n\n"
            f"Specification:\n{prompt}\n\nCandidate Solution:\n```python\n{sol}\n```\n"
        )

    def _repair_prompt(self, prompt: str, docs: str, sol: str, tests: str, err: str) -> str:
        api = f"\nInstalled API reference:\n{docs}\n" if docs else ""
        return (
            "An adversarial test suite failed on the current solution. Re-read the specification word-for-word:\n"
            "- If the solution violates the spec or has a real bug, start with `VERDICT: FIX_SOLUTION` and output the fixed solution.\n"
            "- If the solution strictly satisfies the spec and the test asserts an undocumented assumption, "
            "start with `VERDICT: TEST_BUG` and return the original solution unchanged.\n"
            "Never add Mock/MagicMock checks into the solution. Output VERDICT line + one ```python ... ``` block."
            f"{api}\nSpecification:\n{prompt}\n\nSolution:\n```python\n{sol}\n```\n\n"
            f"Tests:\n```python\n{tests[:2600]}\n```\n\nFailure:\n```\n{err[:2000]}\n```\n"
        )

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="AdversarialSpecAuditHarness")
        docs = ""
        if parse_libs_field(row.libs):
            try:
                docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()[:2200]
            except Exception:
                docs = ""

        calls = 0
        raw = client.generate(self._draft_prompt(row.instruction_prompt, docs), usage=trace.usage)
        calls += 1
        best_sol = extract_python_code(raw)
        fn = _target_func(row.instruction_prompt, best_sol)
        ok, err = _check_standalone(best_sol, fn, row.instruction_prompt)

        if not ok:
            trace.error_history.append(f"[c1_sa] {err[:400]}")
            fix_p = (
                f"Fix the syntax/import/symbol error in this Python solution.\nReturn ONLY one ```python ... ``` block.\n"
                f"{('API:\n' + docs + '\n') if docs else ''}Task:\n{row.instruction_prompt}\n\n"
                f"Solution:\n```python\n{best_sol}\n```\n\nError:\n```\n{err[:1600]}\n```\n"
            )
            cand = extract_python_code(client.generate(fix_p, usage=trace.usage))
            calls += 1
            ok, err2 = _check_standalone(cand, fn, row.instruction_prompt)
            if ok:
                best_sol = cand
            else:
                trace.error_history.append(f"[c2_sa] {err2[:400]}")
                if cand.strip() and not best_sol.strip():
                    best_sol = cand

        test_code = ""
        if ok and calls < 4:
            raw_t = client.generate(self._audit_test_prompt(row.instruction_prompt, best_sol, fn), usage=trace.usage)
            calls += 1
            test_code = _sanitize_tests(extract_python_code(raw_t), fn)
            if not test_code:
                trace.error_history.append(f"[c{calls}_bad_tests]")

        if ok and test_code:
            passed, terr = run_python_sandbox(_build_script(best_sol, test_code), timeout_sec=15)
            if not passed:
                trace.error_history.append(f"[init_test] {terr[:500]}")
                best_sc, cur_sol, cur_err = _score(terr), best_sol, terr
                while calls < 4:
                    raw_r = client.generate(
                        self._repair_prompt(row.instruction_prompt, docs, cur_sol, test_code, cur_err),
                        usage=trace.usage,
                    )
                    calls += 1
                    verdict, cand = _verdict(raw_r), extract_python_code(raw_r)
                    if verdict == "TEST_BUG" and (not cand.strip() or cand.strip() == best_sol.strip()):
                        break
                    cok, cerr = _check_standalone(cand, fn, row.instruction_prompt)
                    if not cok:
                        trace.error_history.append(f"[c{calls}_sa] {cerr[:400]}")
                        cur_sol, cur_err = (cand if cand.strip() else best_sol), cerr
                        continue
                    cpass, cterr = run_python_sandbox(_build_script(cand, test_code), timeout_sec=15)
                    if cpass:
                        best_sol = cand
                        break
                    trace.error_history.append(f"[c{calls}_test] {cterr[:500]}")
                    csc = _score(cterr)
                    if csc > best_sc:
                        best_sol, best_sc = cand, csc
                    if verdict == "TEST_BUG":
                        break
                    cur_sol, cur_err = cand, cterr

        trace.final_solution = best_sol
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace