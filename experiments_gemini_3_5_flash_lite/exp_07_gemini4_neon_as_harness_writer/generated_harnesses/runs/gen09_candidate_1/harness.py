import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_RUNNER = (
    "\nimport os as _o, sys as _s, tempfile as _t, unittest as _u\n"
    "_st = _u.TestSuite(_u.TestLoader().loadTestsFromTestCase(v) for v in list(globals().values()) "
    "if isinstance(v, type) and issubclass(v, _u.TestCase) and v is not _u.TestCase)\n"
    "_cwd = _o.getcwd()\n"
    "with _t.TemporaryDirectory() as _d:\n"
    "    _o.chdir(_d)\n"
    "    try:\n"
    "        if _st.countTestCases() == 0:\n"
    "            _s.stderr.write('TEST_SUMMARY: 0 0 1\\nNo tests found\\n'); _s.exit(1)\n"
    "        _r = _u.TextTestRunner(stream=_s.stderr, verbosity=1).run(_st)\n"
    "        _s.stderr.write(f'TEST_SUMMARY: {_r.testsRun} {len(_r.failures)} {len(_r.errors)}\\n')\n"
    "        if not _r.wasSuccessful(): _s.exit(1)\n"
    "    finally:\n"
    "        _o.chdir(_cwd)\n"
)


def _target_func(prompt: str) -> str:
    matches = re.findall(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", prompt or "", flags=re.M)
    return matches[-1] if matches else "task_func"


def _prep_code(code: str, strip_func: str = "") -> tuple[list[str], str, bool]:
    if not code or not code.strip():
        return [], "", False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], "", False
    futures: list[str] = []
    body: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            futures.append(ast.unparse(node))
            continue
        if isinstance(node, ast.If):
            cond = ast.unparse(node.test)
            if "__name__" in cond and "__main__" in cond:
                continue
        if strip_func:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == strip_func:
                continue
            if isinstance(node, ast.ImportFrom) and any(a.name == strip_func for a in node.names):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                fn = ast.unparse(node.value.func)
                if fn.endswith((".main", ".exit", "._exit")) or fn in ("main", "exit", "quit"):
                    continue
        body.append(node)
    tree.body = body
    return futures, ast.unparse(tree), True


def _clean_tests(code: str, func_name: str) -> str:
    futures, body, ok = _prep_code(code, strip_func=func_name)
    if not ok or not body.strip() or func_name not in body or "def test_" not in body or "._exit" in body:
        return ""
    return ("\n".join(futures) + "\n" if futures else "") + body


def _run_standalone(sol: str) -> tuple[bool, str]:
    futures, body, ok = _prep_code(sol)
    if not ok or not body.strip():
        return False, "SyntaxError or empty solution."
    script = "\n".join(futures + ['import os as _ho; _ho.environ.setdefault("MPLBACKEND", "Agg")', body])
    return run_python_sandbox(script, timeout_sec=10)


def _run_tests(sol: str, tests: str) -> tuple[bool, str]:
    sf, sb, sok = _prep_code(sol)
    tf, tb, tok = _prep_code(tests)
    if not sok or not tok:
        return False, "Invalid syntax in solution or tests."
    futures = list(dict.fromkeys(sf + tf))
    script = "\n".join(futures + ['import os as _ho; _ho.environ.setdefault("MPLBACKEND", "Agg")', sb, tb, _RUNNER])
    return run_python_sandbox(script, timeout_sec=15)


def _score(err: str) -> tuple[int, int, int]:
    m = re.findall(r"TEST_SUMMARY:\s*(\d+)\s+(\d+)\s+(\d+)", err or "")
    if m:
        ran, fail, errs = map(int, m[-1])
        if ran > 0:
            return (1, -(fail + errs), -errs)
    return (0, -9999, -9999)


def _api_docs(row: DataSetRow) -> str:
    if not parse_libs_field(row.libs):
        return ""
    try:
        return (introspect_libs(row.libs, row.instruction_prompt) or "").strip()[:2000]
    except Exception:
        return ""


class SpecAuditCritiqueHarness(AgenticHarness):
    """Independent white-box specification critique paired with targeted falsification tests."""

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="SpecAuditCritiqueHarness")
        api = _api_docs(row)
        api_sec = f"\nInstalled library API reference:\n{api}\n" if api else ""
        func = _target_func(row.instruction_prompt)

        # Call 1: Spec-grounded draft
        draft_prompt = (
            "Write a complete, self-contained Python solution keeping exact starter imports, constants, and signature.\n"
            "Follow every explicit requirement literally: return types, exact strings/error messages, labels, filtering, "
            "exceptions, and doctests. Avoid unrequested hardcoded library parameters, overly rigid parsers, or broad "
            "`try/except` / undocumented attribute checks on external or mocked objects.\n"
            f"Return ONLY one ```python ... ``` block.{api_sec}\nTask:\n{row.instruction_prompt}\n"
        )
        best_sol = extract_python_code(client.generate(draft_prompt, usage=trace.usage))
        calls = 1
        best_ok, standalone_err = _run_standalone(best_sol)
        if not best_ok:
            trace.error_history.append(f"[call1_standalone] {standalone_err[:400]}")

        # Call 2: Independent white-box spec audit + targeted falsification tests
        err_sec = f"\nStandalone Error:\n{standalone_err[:1000]}\n" if not best_ok else ""
        audit_prompt = (
            f"Act as an independent strict code reviewer auditing `{func}` clause-by-clause against the specification.\n"
            "Check specifically for: (1) literal mismatches in required strings, error messages, labels, keys, or return types; "
            "(2) overly broad `try/except` or unrequested status/attribute checks breaking mocked objects; "
            "(3) unrequested hardcoded defaults (e.g., plot bins) or overly rigid date/string parsing; "
            "(4) missing filtering, zero-count, empty-input, or non-zero exit-code edge cases; (5) API mismatches.\n"
            "First output `AUDIT: CLEAN` or `AUDIT: DEFECTS` followed by up to 5 concise numbered findings.\n"
            f"Then output ONE ```python ... ``` block with a concise `unittest.TestCase` (3-5 `test_*` methods) verifying "
            f"the spec and probing any suspected defects. Assume `{func}` is already in globals; do NOT redefine/import it or "
            f"call `unittest.main()`. Mock network calls minimally; use `tempfile.TemporaryDirectory()` for files.{api_sec}\n"
            f"Specification:\n{row.instruction_prompt}\n\nCandidate Solution:\n```python\n{best_sol}\n```{err_sec}"
        )
        raw_audit = client.generate(audit_prompt, usage=trace.usage)
        calls += 1
        head = "\n".join(raw_audit.splitlines()[:8])
        audit_clean = bool(re.search(r"AUDIT\s*:\s*CLEAN\b", head, re.I)) and not bool(re.search(r"AUDIT\s*:\s*DEFECTS?\b", head, re.I))
        audit_notes = re.split(r"```", raw_audit, maxsplit=1)[0].strip()[:1200]
        test_code = _clean_tests(extract_python_code(raw_audit), func)

        tests_ok, test_err = (False, "")
        if best_ok and test_code:
            tests_ok, test_err = _run_tests(best_sol, test_code)
            if not tests_ok:
                trace.error_history.append(f"[call2_tests] {test_err[:400]}")

        best_passed = best_ok and bool(test_code) and tests_ok
        best_score = (1, 0, 0) if best_passed else (_score(test_err) if (best_ok and test_code) else (0, -9999, -9999))
        need_fix = (not best_ok) or (bool(test_code) and not tests_ok) or (not audit_clean)
        cur_sol = best_sol
        cur_err = standalone_err if not best_ok else (test_err if (test_code and not tests_ok) else "")

        # Calls 3-4: Regression-guarded revision from audit findings & test failures
        while need_fix and calls < 4:
            rev_prompt = (
                "Re-read the specification word-for-word alongside the independent review, tests, and execution output.\n"
                "Distinguish genuine bugs in the solution from overly strict or buggy test assumptions.\n"
                "- If the current solution already satisfies every spec requirement and any failure is purely a test bug, "
                "start with `VERDICT: KEEP`.\n"
                "- Otherwise, start with `VERDICT: FIXED` and return ONE complete, self-contained corrected ```python ... ``` "
                f"solution. Never add mock-specific checks (`MagicMock`/`Mock`) into the solution.{api_sec}\n"
                f"Specification:\n{row.instruction_prompt}\n\nCurrent Solution:\n```python\n{cur_sol}\n```\n\n"
                f"Reviewer Audit:\n{audit_notes}\n\nTests:\n```python\n{test_code[:2200]}\n```\n\n"
                f"Execution Output:\n{cur_err[:1800]}\n"
            )
            raw_rev = client.generate(rev_prompt, usage=trace.usage)
            calls += 1
            if re.search(r"VERDICT\s*:\s*KEEP\b", "\n".join(raw_rev.splitlines()[:8]), re.I) and best_ok:
                break
            cand = extract_python_code(raw_rev)
            cand_ok, cand_err = _run_standalone(cand)
            if not cand_ok:
                trace.error_history.append(f"[call{calls}_standalone] {cand_err[:400]}")
                if _prep_code(cand)[2] and not _prep_code(best_sol)[2]:
                    best_sol = cand
                cur_sol, cur_err = (cand if _prep_code(cand)[2] else best_sol), cand_err
                continue
            if test_code:
                c_pass, c_terr = _run_tests(cand, test_code)
                if c_pass:
                    best_sol, best_ok, best_passed = cand, True, True
                    break
                trace.error_history.append(f"[call{calls}_tests] {c_terr[:400]}")
                c_score = _score(c_terr)
                if (not best_ok) or (not best_passed and c_score > best_score):
                    best_sol, best_ok, best_score = cand, True, c_score
                cur_sol, cur_err = cand, c_terr
            else:
                best_sol, best_ok = cand, True
                break

        trace.final_solution = best_sol
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace