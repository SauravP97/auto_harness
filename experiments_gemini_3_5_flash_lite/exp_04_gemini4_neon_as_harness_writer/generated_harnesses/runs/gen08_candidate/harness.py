import ast
import json
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_DIFF_RE = re.compile(r"<<<DIFF>>>(.*?)<<<ENDDIFF>>>", flags=re.DOTALL)
_UNEXPECTED_EXCS = frozenset({
    "AssertionError", "NameError", "UnboundLocalError", "SyntaxError",
    "IndentationError", "AttributeError", "TypeError", "ZeroDivisionError",
    "ImportError", "ModuleNotFoundError", "KeyError", "IndexError",
})

_RUNNER = r"""
import json, math, os, random, sys, tempfile, traceback, types
try:
    import matplotlib
    matplotlib.use("Agg")
except Exception:
    pass

def _norm(v, d=0):
    if d > 3:
        return repr(v)[:100]
    if v is None or isinstance(v, (bool, int)):
        return v
    if isinstance(v, float):
        return "nan" if math.isnan(v) else ("inf" if math.isinf(v) else round(v, 5))
    if isinstance(v, (str, bytes)):
        return repr(v)[:140]
    if isinstance(v, dict):
        return {str(k): _norm(v[k], d + 1) for k in sorted(v, key=str)[:12]}
    if isinstance(v, (list, tuple)):
        return [type(v).__name__, len(v), [_norm(x, d + 1) for x in v[:12]]]
    if isinstance(v, set):
        return ["set", sorted((_norm(x, d + 1) for x in v), key=repr)[:12]]
    if hasattr(v, "wkt"):
        return ["geom", str(v.wkt)[:140]]
    if hasattr(v, "patches") and hasattr(v, "lines") and hasattr(v, "get_title"):
        return {"Axes": True, "title": v.get_title(), "xlabel": v.get_xlabel(), "ylabel": v.get_ylabel(), "patches": len(v.patches), "lines": len(v.lines), "collections": len(v.collections)}
    if hasattr(v, "axes") and hasattr(v, "savefig"):
        return {"Fig": [_norm(a, d + 1) for a in v.axes[:4]]}
    if hasattr(v, "shape") and hasattr(v, "columns"):
        info = {"DF": list(v.shape), "cols": [str(c) for c in v.columns[:12]]}
        if hasattr(v, "geometry"):
            try: info["geom"] = [str(g.wkt)[:80] for g in list(v.geometry)[:5]]
            except Exception: pass
        try: info["head"] = _norm(v.head(4).to_dict(), d + 1)
        except Exception: pass
        return info
    if hasattr(v, "shape") and hasattr(v, "dtype"):
        try: flat = (v.iloc[:12] if hasattr(v, "iloc") else v.reshape(-1)[:12]).tolist()
        except Exception: flat = []
        return {"arr": list(v.shape), "dtype": str(v.dtype), "sample": _norm(flat, d + 1)}
    return [type(v).__name__, repr(v)[:120]]

res = {"load_err": "", "probe_load_err": "", "probes": {}}
_orig = os.getcwd()
with tempfile.TemporaryDirectory() as _tmp:
    try:
        os.chdir(_tmp)
        ns = {"__name__": "solution"}
        try:
            exec(compile(__SOL__, "<solution>", "exec"), ns)
        except BaseException:
            res["load_err"] = traceback.format_exc()[-400:]
        if not res["load_err"] and __PROBES__.strip():
            mod = types.ModuleType("solution"); mod.__dict__.update(ns); sys.modules["solution"] = mod
            pns = dict(ns); pns["__name__"] = "probes"
            try:
                exec(compile(__PROBES__, "<probes>", "exec"), pns)
            except BaseException:
                res["probe_load_err"] = traceback.format_exc()[-300:]
            if not res["probe_load_err"]:
                names = sorted(k for k, fn in pns.items() if callable(fn) and (k.startswith("probe_") or k.startswith("test_")) and fn is not ns.get(k))
                for i, name in enumerate(names):
                    sub = os.path.join(_tmp, f"p_{i}")
                    os.makedirs(sub, exist_ok=True); os.chdir(sub)
                    random.seed(42)
                    try:
                        import numpy as _np; _np.random.seed(42)
                    except Exception:
                        pass
                    try:
                        res["probes"][name] = {"ok": True, "val": _norm(pns[name]())}
                    except BaseException as e:
                        res["probes"][name] = {"ok": False, "exc": type(e).__name__, "msg": str(e)[:140]}
                    finally:
                        os.chdir(_tmp)
                        try:
                            import matplotlib.pyplot as _plt; _plt.close("all")
                        except Exception:
                            pass
    finally:
        os.chdir(_orig)
sys.stderr.write("\n<<<DIFF>>>" + json.dumps(res, default=str) + "<<<ENDDIFF>>>\n")
sys.exit(1)
"""


def _valid_syntax(code: str) -> bool:
    if not code or not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _eval_in_sandbox(sol_code: str, probes_code: str) -> dict:
    if not _valid_syntax(sol_code):
        return {"load_err": "Empty or syntactically invalid solution", "probe_load_err": "", "probes": {}}
    script = re.sub(
        r"__SOL__|__PROBES__",
        lambda m: repr(sol_code if m.group(0) == "__SOL__" else probes_code),
        _RUNNER,
    )
    _, out = run_python_sandbox(script, timeout_sec=10)
    match = _DIFF_RE.search(out or "")
    if not match:
        return {"load_err": (out or "Sandbox execution failed or timed out")[-350:], "probe_load_err": "", "probes": {}}
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return {"load_err": "Malformed sandbox report", "probe_load_err": "", "probes": {}}


def _score_candidate(code: str, res: dict) -> tuple[int, int, int, int]:
    loaded = int(_valid_syntax(code) and not res.get("load_err"))
    probes = res.get("probes", {})
    bad = sum(1 for v in probes.values() if not v.get("ok") and v.get("exc") in _UNEXPECTED_EXCS)
    ok = sum(1 for v in probes.values() if v.get("ok"))
    return (loaded, -bad, ok, int(bool(code.strip())))


class DualStrategyDiffHarness(AgenticHarness):
    """Generates two independent implementations, differentially tests them, and resolves disagreements via spec."""

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="DualStrategyDiffHarness")
        libs = parse_libs_field(row.libs)
        spec = row.instruction_prompt.strip()
        try:
            docs = introspect_libs(row.libs, row.instruction_prompt) or ""
        except Exception:
            docs = ""
        api_block = f"INSTALLED LIBRARY API REFERENCE:\n{docs.strip()[:1400]}\n\n" if docs.strip() else ""

        # Call 1: Implementation A (direct, idiomatic strategy).
        prompt_a = (
            f"{spec}\n\nAvailable libraries: {libs}.\n{api_block}"
            "Implement a direct, idiomatic solution strictly faithful to the specification, preserving "
            "starter imports, constants, and signatures. Handle boundary and invalid inputs as specified. "
            "Return ONLY one complete, self-contained ```python ... ``` block."
        )
        code_a = extract_python_code(client.generate(prompt_a, usage=trace.usage, max_output_tokens=8192)).strip()

        # Call 2: Implementation B (independent alternative strategy).
        prompt_b = (
            f"{spec}\n\nAvailable libraries: {libs}.\n{api_block}"
            "Write an INDEPENDENT implementation using an alternative algorithmic or structural strategy "
            "(different library/data idioms or explicit step-by-step decomposition). Audit edge cases carefully: "
            "empty/zero inputs, required exceptions (e.g., ValueError), return types/shapes/labels, coordinate "
            "order, and RNG seeding. Preserve starter imports, constants, and signatures. "
            "Return ONLY one complete, self-contained ```python ... ``` block."
        )
        code_b = extract_python_code(client.generate(prompt_b, usage=trace.usage, max_output_tokens=8192)).strip()

        # Call 3: Deterministic spec-derived differential probes.
        prompt_probes = (
            f"{spec}\n\nAvailable libraries: {libs}.\n"
            "Write 5 to 6 concise, deterministic `def probe_*():` functions (0 arguments) to compare "
            "candidate implementations using ONLY the specification above.\n"
            "- Assume starter functions/classes/constants are already defined in globals.\n"
            "- Cover typical inputs, empty/zero/boundary inputs, invalid inputs (where exceptions may be raised), "
            "and key return types/structures/trends.\n"
            "- Keep probes deterministic (set random seeds or pass explicit seeds; mock any network calls).\n"
            "- Return computed values (or deterministic summaries) and let exceptions propagate naturally.\n"
            "- Do NOT call sys.exit() or unittest.main(). Return ONLY one ```python ... ``` block."
        )
        probes = extract_python_code(client.generate(prompt_probes, usage=trace.usage, max_output_tokens=2048)).strip()
        calls = 3

        res_a = _eval_in_sandbox(code_a, probes)
        res_b = _eval_in_sandbox(code_b, probes)
        all_names = sorted(set(res_a["probes"]) | set(res_b["probes"]))
        diffs, shared_errs = [], []
        for name in all_names:
            va, vb = res_a["probes"].get(name), res_b["probes"].get(name)
            if va != vb:
                diffs.append({"probe": name, "a": va, "b": vb})
            elif va and not va.get("ok") and va.get("exc") in _UNEXPECTED_EXCS:
                shared_errs.append({"probe": name, "err": va})

        clean_agree = (
            not res_a["load_err"] and not res_b["load_err"]
            and not res_a["probe_load_err"] and not res_b["probe_load_err"]
            and bool(all_names) and not diffs and not shared_errs
        )

        final_code = code_a if _score_candidate(code_a, res_a) >= _score_candidate(code_b, res_b) else code_b

        # Call 4: Resolve disagreements or errors strictly against explicit specification requirements.
        if not clean_agree:
            report = {
                "a_load_err": res_a["load_err"],
                "b_load_err": res_b["load_err"],
                "probe_load_err": res_a["probe_load_err"] or res_b["probe_load_err"],
                "disagreements": diffs[:6],
                "shared_errors": shared_errs[:4],
                "agreed_probes": [n for n in all_names if res_a["probes"].get(n) == res_b["probes"].get(n)][:6],
            }
            trace.error_history.append(f"Diff resolution triggered: {json.dumps(report)[:400]}")
            prompt_resolve = (
                "Two independent implementations were compared on deterministic spec-derived probes and "
                "disagreed or errored. Resolve every disagreement using ONLY explicit requirements in the "
                "specification. Do NOT assume either implementation is automatically correct.\n\n"
                f"SPECIFICATION:\n{spec}\n\n{api_block}"
                f"IMPLEMENTATION A:\n```python\n{code_a}\n```\n\n"
                f"IMPLEMENTATION B:\n```python\n{code_b}\n```\n\n"
                f"PROBES:\n```python\n{probes[:2000]}\n```\n\n"
                f"COMPARISON REPORT:\n{json.dumps(report, indent=2)[:2200]}\n\n"
                "Verify each disagreement against the spec (return types/values, empty/zero inputs, required "
                "exceptions, library APIs, starter signatures/constants) and output the single most faithful, "
                "complete, self-contained solution in one ```python ... ``` block."
            )
            resolved = extract_python_code(client.generate(prompt_resolve, usage=trace.usage, max_output_tokens=8192)).strip()
            calls = 4
            res_r = _eval_in_sandbox(resolved, probes if all_names else "")
            score_r = _score_candidate(resolved, res_r)
            best_ab = max(_score_candidate(code_a, res_a), _score_candidate(code_b, res_b))
            if score_r[0] == 1 and (score_r[1] >= best_ab[1] or best_ab[0] == 0):
                final_code = resolved
            else:
                trace.error_history.append(f"Resolved candidate rejected (load_err={res_r['load_err'][:150]}); kept best draft.")

        trace.final_solution = final_code
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace