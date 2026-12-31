import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_RUNNER = r'''
import os as _os, sys as _sys, tempfile as _tf, unittest as _ut
def _run():
    ld, su = _ut.TestLoader(), _ut.TestSuite()
    for o in list(globals().values()):
        if isinstance(o, type) and issubclass(o, _ut.TestCase) and o is not _ut.TestCase:
            su.addTests(ld.loadTestsFromTestCase(o))
    if su.countTestCases() == 0:
        class _W(_ut.TestCase): pass
        for n, f in list(globals().items()):
            if n.startswith("test_") and callable(f): setattr(_W, n, staticmethod(f))
        su.addTests(ld.loadTestsFromTestCase(_W))
    cwd = _os.getcwd()
    with _tf.TemporaryDirectory() as td:
        _os.chdir(td)
        try:
            res = _ut.TextTestRunner(stream=_sys.stderr, verbosity=0).run(su)
            ran = res.testsRun
            passed = ran - len(res.failures) - len(res.errors)
            if ran == 0 or not res.wasSuccessful():
                for tag, items in (("ERR", res.errors[:3]), ("FAIL", res.failures[:3])):
                    for t, tb in items: _sys.stderr.write(f"=== {tag} {t} ===\n{tb[-900:]}\n")
                _sys.stderr.write(f"METRICS:{passed}/{ran}/{len(res.errors)}\n")
                _sys.exit(1)
            print(f"METRICS:{passed}/{ran}/0")
        finally:
            try:
                import matplotlib.pyplot as _plt; _plt.close("all")
            except Exception:
                pass
            _os.chdir(cwd)
_run()
'''


def _extract_code(raw: str) -> str:
    code = extract_python_code(raw or "")
    try:
        if code.strip():
            ast.parse(code)
            return code
    except SyntaxError:
        pass
    for blk in reversed(re.findall(r"```(?:python)?\s*\n(.*?)```", raw or "", re.S | re.I)):
        try:
            ast.parse(blk)
            return blk.strip()
        except SyntaxError:
            pass
    return code


def _target_func(prompt: str) -> str:
    matches = re.findall(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", prompt or "", re.M)
    return matches[-1] if matches else "task_func"


def _prep_code(code: str, strip_func: str = "") -> tuple[list[str], str]:
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return [], ""
    futures, body = [], []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            futures.append(ast.unparse(node))
            continue
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            test_src = ast.unparse(node.test)
            if "__name__" in test_src and "__main__" in test_src:
                continue
        if strip_func:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == strip_func:
                continue
            if isinstance(node, ast.ImportFrom) and any(a.name == strip_func for a in node.names):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                fn = ast.unparse(node.value.func)
                if fn.endswith((".main", "._exit", ".exit")) or fn in ("main", "exit", "quit"):
                    continue
        body.append(node)
    tree.body = body
    return futures, ast.unparse(tree)


def _check_standalone(code: str, func_name: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code or "")
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    top = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    top |= {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    if func_name not in top:
        return False, f"Missing top-level definition '{func_name}'."
    futures, body = _prep_code(code)
    hdr = "\n".join(dict.fromkeys(futures))
    script = f'{hdr}\nimport os as _ho\n_ho.environ.setdefault("MPLBACKEND", "Agg")\n{body}\n'
    return run_python_sandbox(script, timeout_sec=10)


def _run_tests(sol: str, test_code: str, func_name: str) -> tuple[tuple[int, int, int, int], str]:
    sf, sb = _prep_code(sol)
    tf, tb = _prep_code(test_code, strip_func=func_name)
    if not sb or not tb:
        return (0, -999, 0, 0), "Invalid solution or test code."
    hdr = "\n".join(dict.fromkeys(sf + tf))
    script = f'{hdr}\nimport os as _ho\n_ho.environ.setdefault("MPLBACKEND", "Agg")\n{sb}\n{tb}\n{_RUNNER}'
    ok, out = run_python_sandbox(script, timeout_sec=15)
    found = re.findall(r"METRICS:(\d+)/(\d+)/(\d+)", out or "")
    if found:
        passed, ran, errs = (int(x) for x in found[-1])
        if ran > 0:
            return (1 if (ok and passed == ran and errs == 0) else 0, -errs, passed, ran), out
    return ((1, 0, 1, 1) if ok else (0, -999, 0, 0)), out


class DifferentialSelectHarness(AgenticHarness):
    """Dual-candidate generation with differential specification testing and regression-safe synthesis."""

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="DifferentialSelectHarness")
        func_name = _target_func(row.instruction_prompt)
        api_docs = ""
        if parse_libs_field(row.libs):
            try:
                api_docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()[:2200]
            except Exception:
                api_docs = ""
        api_blk = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        calls = 0

        # Call 1: Direct, literal spec-faithful candidate
        p1 = (
            "Write a complete, self-contained Python solution with all required imports.\n"
            "Keep the exact starter imports, constants, and function signature. Satisfy every literal "
            "requirement (return types, exact names/labels/strings/errors, doctests) using installed APIs.\n"
            f"Return ONLY one ```python ... ``` block.\n{api_blk}\nTask:\n{row.instruction_prompt}\n"
        )
        cand_a = _extract_code(client.generate(p1, usage=trace.usage)); calls += 1
        ok_a, err_a = _check_standalone(cand_a, func_name)

        # Call 2: Independent pitfall-aware defensive candidate
        p2 = (
            "Write an independent, defensive, self-contained Python solution for the task below.\n"
            "Before coding, carefully account for subtle pitfalls: flexible input parsing (e.g., date/time "
            "or string formats when unspecified), empty/missing/zero-count entries, exact required output "
            "strings/error messages/labels/binning/types, and installed library API behavior. Do not add "
            "unrequested rounding or suppress real errors.\n"
            f"Return ONLY one ```python ... ``` block.\n{api_blk}\nTask:\n{row.instruction_prompt}\n"
        )
        cand_b = _extract_code(client.generate(p2, usage=trace.usage)); calls += 1
        ok_b, err_b = _check_standalone(cand_b, func_name)

        valid: list[str] = []
        for cand, ok, err, tag in ((cand_a, ok_a, err_a, "candA"), (cand_b, ok_b, err_b, "candB")):
            if ok:
                if all(cand.strip() != v.strip() for v in valid):
                    valid.append(cand)
            else:
                trace.error_history.append(f"[{tag}_standalone] {err[:400]}")

        if not valid and calls < 4:
            p_fix = (
                "Fix the standalone syntax/import error below while strictly obeying the specification.\n"
                f"Return ONLY one ```python ... ``` block.\n{api_blk}\nTask:\n{row.instruction_prompt}\n\n"
                f"Code:\n```python\n{cand_a or cand_b}\n```\n\nError:\n{err_a or err_b}\n"
            )
            repaired = _extract_code(client.generate(p_fix, usage=trace.usage)); calls += 1
            ok_r, err_r = _check_standalone(repaired, func_name)
            if ok_r:
                valid.append(repaired)
            else:
                trace.error_history.append(f"[repair_standalone] {err_r[:400]}")

        best_sol = valid[0] if valid else (cand_a or cand_b)
        best_score, best_err, test_code = (0, -999, 0, 0), "", ""

        # Call 3: Differential specification test suite comparing independent candidates
        if valid and calls < 4:
            if len(valid) == 2:
                cand_section = (
                    "Compare Candidate A and Candidate B below as UNTRUSTED implementations. Probe every "
                    "behavioral difference between them using ONLY the Task Specification as ground truth.\n\n"
                    f"Candidate A:\n```python\n{valid[0][:2400]}\n```\n\n"
                    f"Candidate B:\n```python\n{valid[1][:2400]}\n```\n"
                )
            else:
                cand_section = (
                    "Audit the UNTRUSTED candidate below and target its weakest assumptions against the spec.\n\n"
                    f"Candidate:\n```python\n{valid[0][:2600]}\n```\n"
                )
            p_test = (
                f"Write a concise `unittest.TestCase` suite (5-6 `test_*` methods) verifying `{func_name}` "
                "strictly against the Task Specification.\n"
                "Cover core requirements, doctests, return types, exact required strings/labels/exceptions, "
                "and edge cases (missing/empty items, varied valid input formats, error paths).\n"
                f"Rules: `{func_name}` is already in globals (do NOT redefine/import it). No `unittest.main()`. "
                "Mock network calls; use `tempfile.TemporaryDirectory()` for files; assert ONLY spec-guaranteed behavior.\n"
                f"Return ONLY one ```python ... ``` block.\n\nTask:\n{row.instruction_prompt}\n\n{cand_section}"
            )
            test_code = _extract_code(client.generate(p_test, usage=trace.usage)); calls += 1
            for idx, cand in enumerate(valid):
                score, out = _run_tests(cand, test_code, func_name)
                if idx == 0 or score > best_score:
                    best_sol, best_score, best_err = cand, score, out
                if score[0] == 0:
                    trace.error_history.append(f"[diff_test_c{idx}] score={score} {out[:400]}")

        # Call 4: Targeted synthesis/repair if no candidate passed all tests
        if valid and calls < 4 and best_score[0] == 0:
            if best_score[3] > 0:
                p4 = (
                    "Tests failed against the best candidate below. Check every failure strictly against the "
                    "Task Specification: fix all genuine bugs/omissions (input parsing, exact strings/labels, "
                    "API compatibility, edge cases) while preserving passing behavior. Ignore any assertion "
                    "that clearly contradicts the spec. Never add mock artifacts.\n"
                    f"Return ONLY one ```python ... ``` block.\n{api_blk}\nTask:\n{row.instruction_prompt}\n\n"
                    f"Current Solution:\n```python\n{best_sol}\n```\n\n"
                    f"Tests:\n```python\n{test_code[:2200]}\n```\n\nFailure Output:\n{best_err[:1800]}\n"
                )
            elif len(valid) == 2:
                p4 = (
                    "Compare Candidate A and Candidate B strictly against the Task Specification and output "
                    "the single best complete Python solution (fixing any subtle spec violation or edge case).\n"
                    f"Return ONLY one ```python ... ``` block.\n{api_blk}\nTask:\n{row.instruction_prompt}\n\n"
                    f"Candidate A:\n```python\n{valid[0]}\n```\n\nCandidate B:\n```python\n{valid[1]}\n```\n"
                )
            else:
                p4 = ""
            if p4:
                synth = _extract_code(client.generate(p4, usage=trace.usage)); calls += 1
                ok_s, err_s = _check_standalone(synth, func_name)
                if ok_s:
                    if best_score[3] > 0:
                        s_score, s_out = _run_tests(synth, test_code, func_name)
                        if s_score > best_score:
                            best_sol = synth
                        else:
                            trace.error_history.append(f"[call4_no_improve] score={s_score} {s_out[:350]}")
                    else:
                        best_sol = synth
                else:
                    trace.error_history.append(f"[call4_standalone] {err_s[:400]}")

        trace.final_solution = best_sol
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace