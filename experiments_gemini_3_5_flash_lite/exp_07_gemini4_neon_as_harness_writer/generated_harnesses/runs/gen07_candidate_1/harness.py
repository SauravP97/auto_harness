import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_RUNNER = r'''
import os as _ros, sys as _rsys, tempfile as _rtmp, traceback as _rtb, unittest as _rut
def _harness_run_tests():
    ld, st = _rut.TestLoader(), _rut.TestSuite()
    for o in list(globals().values()):
        if isinstance(o, type) and issubclass(o, _rut.TestCase) and o is not _rut.TestCase:
            st.addTests(ld.loadTestsFromTestCase(o))
    cwd = _ros.getcwd()
    with _rtmp.TemporaryDirectory() as td:
        _ros.chdir(td)
        try:
            if st.countTestCases() > 0:
                r = _rut.TextTestRunner(stream=_rsys.stderr, verbosity=1).run(st)
                ran, bad = r.testsRun, len(r.failures) + len(r.errors)
                if ran == 0 or bad:
                    for t, tb in (r.failures + r.errors)[:5]:
                        _rsys.stderr.write(f"=== {t} ===\n{tb[-1000:]}\n")
                    _rsys.stderr.write(f"TEST_SCORE:{max(0, ran - bad)}:{ran}\n")
                    _rsys.exit(1)
            else:
                fns = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
                if not fns:
                    _rsys.stderr.write("TEST_SCORE:0:0\n")
                    _rsys.exit(1)
                bad = 0
                for n, f in fns:
                    try:
                        f()
                    except Exception:
                        bad += 1
                        _rsys.stderr.write(f"=== {n} ===\n{_rtb.format_exc()[-1000:]}\n")
                if bad:
                    _rsys.stderr.write(f"TEST_SCORE:{len(fns) - bad}:{len(fns)}\n")
                    _rsys.exit(1)
        finally:
            try:
                import matplotlib.pyplot as _rplt
                _rplt.close("all")
            except Exception:
                pass
            _ros.chdir(cwd)
_harness_run_tests()
'''


def _extract_func_name(prompt: str, fallback: str = "") -> str:
    hits = re.findall(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", prompt or "", re.M)
    if hits:
        return hits[-1]
    try:
        fns = [n.name for n in ast.parse(fallback).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if fns:
            return "task_func" if "task_func" in fns else fns[-1]
    except SyntaxError:
        pass
    return "task_func"


def _strip_main(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    lines = code.splitlines()
    for n in tree.body:
        if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test) and "__main__" in ast.unparse(n.test):
            for i in range(n.lineno - 1, min(getattr(n, "end_lineno", n.lineno), len(lines))):
                lines[i] = ""
    return "\n".join(lines)


def _build_script(sol: str, tests: str = "") -> str:
    futures, sol_lines, test_lines = [], [], []
    for src, dst in ((_strip_main(sol), sol_lines), (tests, test_lines)):
        for line in src.splitlines():
            if re.match(r"^\s*from\s+__future__\s+import\s+", line):
                futures.append(line.strip())
            else:
                dst.append(line)
    parts = list(dict.fromkeys(futures))
    parts.append('import os as _h_os\n_h_os.environ.setdefault("MPLBACKEND", "Agg")')
    parts.append("\n".join(sol_lines))
    if tests:
        parts.extend(["\n".join(test_lines), _RUNNER])
    return "\n".join(parts)


def _sanitize_tests(code: str, func_name: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    body = []
    for n in tree.body:
        if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test) and "__main__" in ast.unparse(n.test):
            continue
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func_name:
            continue
        if isinstance(n, ast.ImportFrom) and any(a.name == func_name for a in n.names):
            continue
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
            fn = n.value.func
            if (isinstance(fn, ast.Attribute) and fn.attr in ("main", "exit", "_exit")) or (
                isinstance(fn, ast.Name) and fn.id in ("main", "exit", "quit")
            ):
                continue
        body.append(n)
    tree.body = body
    has_ref = has_test = has_assert = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "_exit":
            return ""
        if (isinstance(n, ast.Name) and n.id == func_name) or (isinstance(n, ast.Attribute) and n.attr == func_name):
            has_ref = True
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"):
            has_test = True
        if isinstance(n, ast.Assert) or (
            isinstance(n, ast.Call)
            and (
                (isinstance(n.func, ast.Attribute) and (n.func.attr.startswith("assert") or n.func.attr == "fail"))
                or (isinstance(n.func, ast.Name) and n.func.id.startswith("assert"))
            )
        ):
            has_assert = True
    return ast.unparse(tree) if (has_ref and has_test and has_assert) else ""


def _eval_candidate(sol: str, test_code: str, func_name: str, prompt: str) -> tuple[tuple[int, int, int], str]:
    if not sol or not sol.strip():
        return (-1, 0, -1), "Empty solution"
    try:
        tree = ast.parse(sol)
    except SyntaxError as exc:
        return (0, 0, -1), f"SyntaxError: {exc}"
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func_name for n in tree.body):
        return (0, 0, -1), f"Missing top-level function '{func_name}'"
    if any(isinstance(n, ast.Name) and n.id in ("MagicMock", "Mock") and n.id not in prompt for n in ast.walk(tree)):
        return (0, 0, -1), "Solution leaks mock artifacts"
    if test_code:
        ok, out = run_python_sandbox(_build_script(sol, test_code), timeout_sec=15)
        if ok:
            return (3, 0, 0), ""
        m = re.findall(r"TEST_SCORE:(\d+):(\d+)", out or "")
        if m and int(m[-1][1]) > 0:
            passed, ran = int(m[-1][0]), int(m[-1][1])
            return (2, passed, -(ran - passed)), out
        ok_s, err_s = run_python_sandbox(_build_script(sol), timeout_sec=10)
        return ((1, 0, 0), out) if ok_s else ((0, 0, -1), err_s or out)
    ok_s, err_s = run_python_sandbox(_build_script(sol), timeout_sec=10)
    return ((1, 0, 0), "") if ok_s else ((0, 0, -1), err_s)


class DifferentialSelectVerifyHarness(AgenticHarness):
    """Dual-candidate generation, differential specification testing, and evidence-guided synthesis."""

    def _api_docs(self, row: DataSetRow) -> str:
        if not parse_libs_field(row.libs):
            return ""
        try:
            docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
            return docs[:2000]
        except Exception:
            return ""

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="DifferentialSelectVerifyHarness")
        api = self._api_docs(row)
        api_blk = f"\nInstalled library API reference:\n{api}\n" if api else ""
        calls = 0

        # Call 1: Direct literal implementation (Candidate A)
        p1 = (
            "Write a complete, self-contained Python solution for the task below.\n"
            "- Keep exact starter imports, constants, and function signature.\n"
            "- Follow every explicit requirement literally: return types, exact strings/labels/keys, defaults, and exceptions.\n"
            "- Avoid unrequested library parameters, extra transformations, or broad except blocks that hide errors.\n"
            f"Return ONLY one ```python ... ``` code block.\n{api_blk}\nTask:\n{row.instruction_prompt}\n"
        )
        sol_a = extract_python_code(client.generate(p1, usage=trace.usage))
        calls += 1
        func_name = _extract_func_name(row.instruction_prompt, sol_a)

        # Call 2: Independent pitfall-aware implementation (Candidate B)
        p2 = (
            "Write an independent, complete, self-contained Python solution for the task below.\n"
            "Pay special attention to subtle specification pitfalls:\n"
            "- Use every starter parameter properly and honor starter imports/constants.\n"
            "- Handle boundary/empty cases, flexible input formats (e.g., varied date/string formats unless fixed), and exact filtering/counting rules.\n"
            "- Scope try/except tightly to the exact failing call and specific exception type; never let error handling swallow unrelated bugs or mock behaviors.\n"
            "- Keep library defaults unless the specification explicitly requests an option.\n"
            f"Return ONLY one ```python ... ``` code block.\n{api_blk}\nTask:\n{row.instruction_prompt}\n"
        )
        sol_b = extract_python_code(client.generate(p2, usage=trace.usage))
        calls += 1

        # Call 3: Differential specification test suite (blind if A and B are identical)
        differ = bool(sol_a.strip() and sol_b.strip() and sol_a.strip() != sol_b.strip())
        diff_blk = (
            "Compare Candidate A and Candidate B below against the specification, and include focused tests that "
            "distinguish any behavioral differences (parsing, default vs explicit args, filtering, exception scoping, exact outputs).\n"
            f"Candidate A:\n```python\n{sol_a[:2400]}\n```\nCandidate B:\n```python\n{sol_b[:2400]}\n```\n"
            if differ
            else ""
        )
        p3 = (
            f"Write a concise `unittest.TestCase` suite (4-6 test_* methods) to verify `{func_name}` strictly against the specification.\n"
            "- Cover normal cases, any doctest examples verbatim, boundary cases, and explicitly specified exceptions.\n"
            "- Assert ONLY requirements stated or implied by the specification; never assert undocumented details.\n"
            f"- Assume `{func_name}` is already defined globally (do NOT import/redefine it). Do NOT call unittest.main() or sys.exit().\n"
            "- Mock external/network calls minimally with `unittest.mock.patch`; use `tempfile.TemporaryDirectory()` for files.\n"
            f"Return ONLY one ```python ... ``` code block.\n\nTask:\n{row.instruction_prompt}\n\n{diff_blk}"
        )
        test_code = _sanitize_tests(extract_python_code(client.generate(p3, usage=trace.usage)), func_name)
        calls += 1
        if not test_code:
            trace.error_history.append("[call3] Invalid or empty test suite")

        sc_a, err_a = _eval_candidate(sol_a, test_code, func_name, row.instruction_prompt)
        sc_b, err_b = _eval_candidate(sol_b, test_code, func_name, row.instruction_prompt) if differ else (sc_a, err_a)
        best_sol, best_sc = (sol_b, sc_b) if sc_b > sc_a else (sol_a, sc_a)
        if err_a:
            trace.error_history.append(f"[cand_a] {err_a[:500]}")
        if differ and err_b:
            trace.error_history.append(f"[cand_b] {err_b[:500]}")

        # Call 4: Evidence-guided synthesis when neither candidate passed all tests (or tests were invalid)
        need_synth = (test_code and best_sc[0] < 3) or (not test_code and (best_sc[0] < 1 or differ))
        if need_synth and calls < 4:
            cand_b_blk = f"\nCandidate B:\n```python\n{sol_b[:2200]}\n```\nCandidate B Output:\n```\n{err_b[:1400]}\n```\n" if differ else ""
            test_blk = f"\nSpecification Tests:\n```python\n{test_code[:2200]}\n```\n" if test_code else ""
            p4 = (
                "Synthesize ONE complete, specification-faithful Python solution from the candidates and test results below.\n"
                "Re-read the specification word-for-word, combine the correct parts of each candidate, fix all genuine bugs "
                "(ignoring any test assertion that contradicts the specification), and never add mock checks to the solution.\n"
                f"Return ONLY one ```python ... ``` code block.\n{api_blk}\nTask:\n{row.instruction_prompt}\n\n"
                f"Candidate A:\n```python\n{sol_a[:2200]}\n```\nCandidate A Output:\n```\n{err_a[:1400]}\n```\n"
                f"{cand_b_blk}{test_blk}"
            )
            sol_c = extract_python_code(client.generate(p4, usage=trace.usage))
            calls += 1
            sc_c, err_c = _eval_candidate(sol_c, test_code, func_name, row.instruction_prompt)
            if err_c:
                trace.error_history.append(f"[cand_c] {err_c[:500]}")
            if sc_c > best_sc or (not test_code and sc_c >= best_sc and sc_c[0] >= 1):
                best_sol = sol_c

        trace.final_solution = best_sol or sol_a or sol_b
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace