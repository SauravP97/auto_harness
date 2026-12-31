import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_RUNNER = r'''
import os as _os, sys as _sys, tempfile as _tf, traceback as _tb, unittest as _ut
def _run():
    _suite, _loader = _ut.TestSuite(), _ut.TestLoader()
    for _o in list(globals().values()):
        if isinstance(_o, type) and issubclass(_o, _ut.TestCase) and _o is not _ut.TestCase:
            _suite.addTests(_loader.loadTestsFromTestCase(_o))
    _cwd = _os.getcwd()
    with _tf.TemporaryDirectory() as _d:
        _os.chdir(_d)
        try:
            if _suite.countTestCases() > 0:
                _res = _ut.TextTestRunner(stream=_sys.stderr, verbosity=1).run(_suite)
                if _res.testsRun == 0 or not _res.wasSuccessful():
                    _sys.stderr.write(f"\nSUMMARY: ran={_res.testsRun} bad={len(_res.failures)+len(_res.errors)}\n")
                    _sys.exit(1)
            else:
                _fns = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
                if not _fns:
                    _sys.stderr.write("No tests found.\nSUMMARY: ran=0 bad=1\n")
                    _sys.exit(1)
                _bad = 0
                for _k, _f in _fns:
                    try:
                        _f()
                    except Exception:
                        _bad += 1
                        _sys.stderr.write(f"=== {_k} ===\n{_tb.format_exc()[-900:]}\n")
                if _bad:
                    _sys.stderr.write(f"SUMMARY: ran={len(_fns)} bad={_bad}\n")
                    _sys.exit(1)
        finally:
            try:
                import matplotlib.pyplot as _plt
                _plt.close("all")
            except Exception:
                pass
            _os.chdir(_cwd)
_run()
'''


def _extract_func_name(prompt: str, code: str = "") -> str:
    for pattern in (r"^(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\("):
        found = re.findall(pattern, prompt or "", re.M)
        if found:
            return found[-1]
    found = re.findall(r"^(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", code or "", re.M)
    return "task_func" if "task_func" in found else (found[-1] if found else "task_func")


def _strip_nodes(code: str, strip_func: str = "") -> tuple[list[str], str] | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    lines, futures = code.splitlines(), []
    for node in tree.body:
        drop = False
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            futures.append("\n".join(lines[node.lineno - 1 : node.end_lineno]))
            drop = True
        elif isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            test_src = ast.unparse(node.test)
            drop = "__name__" in test_src and "__main__" in test_src
        elif strip_func:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == strip_func:
                drop = True
            elif isinstance(node, ast.ImportFrom) and any(a.name == strip_func for a in node.names):
                drop = True
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                fn = ast.unparse(node.value.func)
                drop = fn.endswith((".main", ".exit", "._exit")) or fn in ("main", "exit", "quit")
        if drop:
            for idx in range(node.lineno - 1, min(node.end_lineno or node.lineno, len(lines))):
                lines[idx] = ""
    return futures, "\n".join(lines)


def _build_script(sol_code: str, test_code: str = "", func_name: str = "") -> str | None:
    sol_res = _strip_nodes(sol_code)
    if sol_res is None:
        return None
    futures, sol_body = sol_res
    parts = ['import os as _h_os\n_h_os.environ.setdefault("MPLBACKEND", "Agg")\n', sol_body]
    if test_code:
        test_res = _strip_nodes(test_code, strip_func=func_name)
        if test_res is None:
            return None
        t_futures, t_body = test_res
        futures = list(dict.fromkeys(futures + t_futures))
        parts.extend(["\n# --- TESTS ---\n", t_body, _RUNNER])
    if futures:
        parts.insert(0, "\n".join(dict.fromkeys(futures)) + "\n")
    return "\n".join(parts)


def _check_standalone(sol: str, func_name: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(sol)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func_name for n in tree.body):
        return False, f"Missing expected top-level function '{func_name}'."
    script = _build_script(sol)
    return run_python_sandbox(script, timeout_sec=10) if script else (False, "Invalid script.")


def _score(err: str) -> tuple[int, int]:
    matches = re.findall(r"SUMMARY:\s*ran=(\d+)\s+bad=(\d+)", err or "")
    if matches:
        ran, bad = int(matches[-1][0]), int(matches[-1][1])
        if ran > 0:
            return (1, -bad)
    return (0, -9999)


class SimplifiedSpecVerifyHarness(AgenticHarness):
    """Task-first prompt simplification with lean blind verification and regression-guarded repair."""

    MAX_CALLS = 4

    def _get_api_docs(self, row: DataSetRow) -> str:
        if not parse_libs_field(row.libs):
            return ""
        try:
            docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
            return docs[:1200]
        except Exception:
            return ""

    def _draft_prompt(self, spec: str, api_docs: str) -> str:
        api = f"\nInstalled API reference:\n{api_docs}\n" if api_docs else ""
        return (
            f"{spec}\n{api}\n"
            "Write a complete, self-contained Python solution with all required imports.\n"
            "- Preserve the exact starter signature, imports, and constants.\n"
            "- Follow every requirement, return type, label/key/error message, and example literally.\n"
            "- Avoid unrequested parameters/transformations or broad `except Exception` blocks that mask errors.\n"
            "Return ONLY one ```python ... ``` block."
        )

    def _test_prompt(self, spec: str, func_name: str) -> str:
        return (
            f"{spec}\n\n"
            f"Write a concise `unittest.TestCase` suite to test `{func_name}` strictly against the specification above.\n"
            f"- Assume `{func_name}` is already defined in globals; do NOT redefine/import it or call `unittest.main()`.\n"
            "- Write 4-5 fast `test_*` methods covering prompt examples, return types/values, edge cases, and specified errors.\n"
            "- Mock external/network calls with `unittest.mock.patch` and use `tempfile.TemporaryDirectory()` for files.\n"
            "- Assert only requirements stated or directly implied by the specification.\n"
            "Return ONLY one ```python ... ``` block."
        )

    def _repair_prompt(self, spec: str, api_docs: str, sol: str, err: str, test_code: str = "") -> str:
        api = f"\nInstalled API reference:\n{api_docs}\n" if api_docs else ""
        tests = f"\nTest suite:\n```python\n{test_code[:1800]}\n```\n" if test_code else ""
        return (
            f"{spec}\n{api}\n"
            f"Current solution:\n```python\n{sol}\n```\n{tests}\n"
            f"Error output:\n```\n{(err or '')[-1600:]}\n```\n\n"
            "Fix any bug, API mismatch, edge-case failure, or missed specification requirement in the solution. "
            "If the failure is caused solely by an incorrect assumption in the test suite rather than the solution, "
            "return the current solution unchanged.\n"
            "Return ONLY one complete ```python ... ``` block."
        )

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="SimplifiedSpecVerifyHarness")
        api_docs = self._get_api_docs(row)
        calls = 0

        best_sol = extract_python_code(client.generate(self._draft_prompt(row.instruction_prompt, api_docs), usage=trace.usage))
        calls += 1
        func_name = _extract_func_name(row.instruction_prompt, best_sol)

        ok, err = _check_standalone(best_sol, func_name)
        if not ok and calls < self.MAX_CALLS:
            trace.error_history.append(f"[standalone] {err[-400:]}")
            cand = extract_python_code(
                client.generate(self._repair_prompt(row.instruction_prompt, api_docs, best_sol, err), usage=trace.usage)
            )
            calls += 1
            cand_ok, cand_err = _check_standalone(cand, func_name)
            if cand_ok:
                best_sol, ok = cand, True
            else:
                trace.error_history.append(f"[standalone_fix] {cand_err[-400:]}")
                if _strip_nodes(cand) is not None and _strip_nodes(best_sol) is None:
                    best_sol = cand

        test_code = ""
        if ok and calls < self.MAX_CALLS:
            raw_tests = extract_python_code(client.generate(self._test_prompt(row.instruction_prompt, func_name), usage=trace.usage))
            calls += 1
            stripped = _strip_nodes(raw_tests, strip_func=func_name)
            if stripped and func_name in stripped[1] and "def test_" in stripped[1] and "._exit(" not in stripped[1]:
                test_code = raw_tests

        if ok and test_code:
            script = _build_script(best_sol, test_code, func_name)
            passed, err = run_python_sandbox(script, timeout_sec=15) if script else (True, "")
            if not passed:
                trace.error_history.append(f"[verify] {err[-500:]}")
                best_score, cur_sol, cur_err = _score(err), best_sol, err
                while calls < self.MAX_CALLS:
                    cand = extract_python_code(
                        client.generate(
                            self._repair_prompt(row.instruction_prompt, api_docs, cur_sol, cur_err, test_code),
                            usage=trace.usage,
                        )
                    )
                    calls += 1
                    if not cand.strip() or cand.strip() == cur_sol.strip():
                        break
                    cand_ok, cand_err = _check_standalone(cand, func_name)
                    if not cand_ok:
                        trace.error_history.append(f"[repair_standalone] {cand_err[-400:]}")
                        cur_sol = cand if _strip_nodes(cand) is not None else best_sol
                        cur_err = cand_err
                        continue
                    cand_script = _build_script(cand, test_code, func_name)
                    cand_passed, cand_err = run_python_sandbox(cand_script, timeout_sec=15) if cand_script else (False, "Build error")
                    if cand_passed:
                        best_sol = cand
                        break
                    trace.error_history.append(f"[repair_test] {cand_err[-500:]}")
                    cand_score = _score(cand_err)
                    if cand_score > best_score:
                        best_sol, best_score = cand, cand_score
                    cur_sol, cur_err = cand, cand_err

        trace.final_solution = best_sol
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace