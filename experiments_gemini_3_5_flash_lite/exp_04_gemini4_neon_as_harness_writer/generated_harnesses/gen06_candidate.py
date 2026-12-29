import ast
import json
import re
import time

from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
from auto_harness_with_tools import introspect_libs, parse_libs_field


def _extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if len(blocks) <= 1:
        return extract_python_code(text)
    valid, with_defs = [], []
    for block in blocks:
        code = block.strip()
        if not code:
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        valid.append(code)
        if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in tree.body):
            with_defs.append(code)
    return max(with_defs or valid, key=len) if valid else extract_python_code(text)


def _run_verification(solution: str, tests: str) -> dict:
    if not solution.strip():
        return {"status": "solution_defect", "summary": "Empty solution."}
    try:
        ast.parse(solution)
    except SyntaxError as e:
        return {"status": "solution_defect", "summary": f"Solution SyntaxError: {e}"}
    if not tests.strip():
        return {"status": "invalid_verification", "summary": "Empty test suite."}
    try:
        ast.parse(tests)
    except SyntaxError as e:
        return {"status": "invalid_verification", "summary": f"Test SyntaxError: {e}"}

    runner = f"""import json, traceback, unittest
try:
    import matplotlib
    matplotlib.use("Agg")
except Exception:
    pass
def _run_tc(cls, name):
    tc = cls(name)
    tc.setUp()
    try:
        getattr(tc, name)()
    finally:
        tc.tearDown()
sol_ns = {{"__name__": "solution"}}
res = {{"status": "ok", "passed": [], "failed": [], "infra": []}}
try:
    exec(compile({solution!r}, "<solution>", "exec"), sol_ns)
except Exception as e:
    res["status"] = "solution_load_error"
    res["exc"] = type(e).__name__
    res["error"] = traceback.format_exc()[-1000:]
    print("__VERIFY__" + json.dumps(res))
    raise SystemExit(0)
test_ns = dict(sol_ns)
test_ns["__name__"] = "tests"
try:
    exec(compile({tests!r}, "<tests>", "exec"), test_ns)
except (Exception, SystemExit) as e:
    res["status"] = "test_load_error"
    res["error"] = traceback.format_exc()[-1000:]
    print("__VERIFY__" + json.dumps(res))
    raise SystemExit(0)
cases = []
for k, v in list(test_ns.items()):
    if k.startswith("test_") and callable(v) and v is not sol_ns.get(k):
        cases.append((k, v))
    elif isinstance(v, type) and issubclass(v, unittest.TestCase) and v is not unittest.TestCase and v is not sol_ns.get(k):
        for m in unittest.defaultTestLoader.getTestCaseNames(v):
            cases.append((k + "." + m, lambda cls=v, name=m: _run_tc(cls, name)))
for name, fn in cases:
    try:
        fn()
        res["passed"].append(name)
    except Exception as e:
        entry = {{"name": name, "exc": type(e).__name__, "tb": traceback.format_exc()[-700:]}}
        if isinstance(e, (MemoryError, PermissionError, TimeoutError, ImportError, ModuleNotFoundError)):
            res["infra"].append(entry)
        else:
            res["failed"].append(entry)
print("__VERIFY__" + json.dumps(res))
"""
    ok, out = run_python_sandbox(runner, timeout_sec=10)
    marker = [ln for ln in out.splitlines() if ln.startswith("__VERIFY__")]
    if not marker:
        low = out.lower()
        status = "infra_failure" if (not ok or "timeout" in low or "memory" in low) else "invalid_verification"
        return {"status": status, "summary": out[-600:]}
    try:
        data = json.loads(marker[-1][len("__VERIFY__"):])
    except json.JSONDecodeError:
        return {"status": "invalid_verification", "summary": "Malformed verification output."}
    if data["status"] == "solution_load_error":
        is_infra = data.get("exc") in {"MemoryError", "PermissionError", "TimeoutError"}
        return {"status": "infra_failure" if is_infra else "solution_defect", "summary": data.get("error", "")}
    if data["status"] == "test_load_error":
        return {"status": "invalid_verification", "summary": data.get("error", "")}
    passed, failed, infra = data["passed"], data["failed"], data["infra"]
    if not (passed or failed or infra):
        return {"status": "invalid_verification", "summary": "No tests executed."}
    if failed:
        return {"status": "failures_found", "passed": passed, "failed": failed, "infra": infra}
    if infra:
        st = "partial_infra" if passed else "infra_failure"
        return {"status": st, "passed": passed, "infra": infra, "summary": json.dumps(infra)[:600]}
    return {"status": "all_passed", "passed": passed}


class IndependentVerifyHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="IndependentVerifyHarness")
        libs = parse_libs_field(row.libs)
        api_docs = introspect_libs(row.libs, row.instruction_prompt).strip()[:2000]
        api_ctx = f"\n\nInstalled library reference:\n{api_docs}" if api_docs else ""

        sol_prompt = (
            f"{row.instruction_prompt.strip()}{api_ctx}\n\n"
            "Carefully follow the exact signature, starter imports, return types, edge cases "
            "(empty/zero/degenerate inputs), and any explicitly required exceptions. "
            "Return one complete self-contained ```python ... ``` block."
        )
        solution = _extract_code(client.generate(sol_prompt, usage=trace.usage))
        trace.turns_used = 1

        test_prompt = (
            f"{row.instruction_prompt.strip()}\n\n"
            f"Allowed libraries: {libs}.\n"
            "Independently write 4-6 concise `def test_*():` verification functions using ONLY the "
            "specification above. Check return types, shapes/columns, deterministic properties, "
            "edge cases, and explicitly documented exceptions. Do NOT assert exact values of unseeded "
            "random outputs, undocumented behavior, or call unittest.main()/sys.exit(). "
            "Return one ```python ... ``` block."
        )
        tests = _extract_code(client.generate(test_prompt, usage=trace.usage))
        trace.turns_used += 1

        ver = _run_verification(solution, tests)
        needs_repair, evidence = False, ""

        if ver["status"] == "solution_defect":
            needs_repair, evidence = True, ver["summary"]
        elif ver["status"] == "failures_found":
            adj_prompt = (
                f"SPECIFICATION:\n{row.instruction_prompt.strip()}\n\n"
                f"SOLUTION:\n```python\n{solution}\n```\n\n"
                f"INDEPENDENT TESTS:\n```python\n{tests}\n```\n\n"
                f"FAILURES:\n{json.dumps(ver['failed'], indent=2)[:2000]}\n\n"
                "Classify whether any failure is a genuine SOLUTION_DEFECT against the specification, "
                "or merely an INCORRECT_TEST / INVALID_VERIFICATION / INFRA_FAILURE. "
                "Start your first line with `VERDICT: SOLUTION_DEFECT` ONLY if there is reliable evidence "
                "that the solution violates the specification; otherwise start with `VERDICT: NO_REPAIR`."
            )
            adj = client.generate(adj_prompt, usage=trace.usage)
            trace.turns_used += 1
            if re.search(r"VERDICT\s*:\s*SOLUTION_DEFECT", adj, re.IGNORECASE):
                needs_repair, evidence = True, adj[:1500]
        elif ver["status"] in {"invalid_verification", "infra_failure", "partial_infra"}:
            audit_prompt = (
                f"SPECIFICATION:\n{row.instruction_prompt.strip()}{api_ctx}\n\n"
                f"SOLUTION:\n```python\n{solution}\n```\n\n"
                f"Automated verification did not complete reliably ({ver['status']}: {ver.get('summary', '')[:400]}).\n"
                "Do not assume the solution is correct. Audit it strictly against the specification for concrete "
                "defects (wrong return type/structure, missing specified exceptions, broken edge cases, API misuse). "
                "Start line 1 with `VERDICT: SOLUTION_DEFECT` ONLY if you find clear defect evidence; "
                "otherwise start with `VERDICT: NO_REPAIR`."
            )
            audit = client.generate(audit_prompt, usage=trace.usage)
            trace.turns_used += 1
            if re.search(r"VERDICT\s*:\s*SOLUTION_DEFECT", audit, re.IGNORECASE):
                needs_repair, evidence = True, audit[:1500]

        if needs_repair:
            rep_prompt = (
                f"{row.instruction_prompt.strip()}{api_ctx}\n\n"
                f"Current solution:\n```python\n{solution}\n```\n\n"
                f"Confirmed defect evidence:\n{evidence}\n\n"
                "Fix ONLY the confirmed specification defect(s) while preserving correct behavior. "
                "Return the complete self-contained code in one ```python ... ``` block."
            )
            repaired = _extract_code(client.generate(rep_prompt, usage=trace.usage))
            trace.turns_used += 1
            if repaired.strip():
                re_ver = _run_verification(repaired, tests)
                old_p = set(ver.get("passed", []))
                new_p = set(re_ver.get("passed", []))
                if ver["status"] == "failures_found":
                    improved = (
                        re_ver["status"] == "all_passed"
                        or (re_ver["status"] == "failures_found" and old_p.issubset(new_p) and len(re_ver["failed"]) < len(ver["failed"]))
                    )
                    if improved:
                        solution = repaired
                elif re_ver["status"] != "solution_defect" and old_p.issubset(new_p):
                    ok_load, _ = run_python_sandbox(f"exec(compile({repaired!r}, '<solution>', 'exec'), {{'__name__': 'solution'}})")
                    if ok_load:
                        solution = repaired

        trace.final_solution = solution
        trace.latency_sec = round(time.time() - t0, 2)
        return trace