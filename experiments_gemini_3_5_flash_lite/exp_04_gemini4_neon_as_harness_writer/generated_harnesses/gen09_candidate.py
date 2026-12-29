import ast
import json
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_MARKER_RE = re.compile(r"<<<R>>>(.*?)<<<R>>>", re.DOTALL)

_RUNNER_BODY = r'''
import json, os, sys, tempfile, traceback, types, unittest
try:
    import matplotlib
    matplotlib.use("Agg")
except Exception:
    pass
orig = os.getcwd()
def _fail(d):
    try:
        os.chdir(orig)
    except Exception:
        pass
    sys.stderr.write("\n<<<R>>>" + json.dumps(d) + "<<<R>>>\n")
    sys.exit(1)
with tempfile.TemporaryDirectory() as root:
    os.chdir(root)
    sol_ns = {"__name__": "solution"}
    try:
        exec(compile(sol_code, "<sol>", "exec"), sol_ns)
    except BaseException as e:
        _fail({"ok": False, "p": 0, "c": 1, "e": type(e).__name__})
    if not t_names:
        os.chdir(orig)
        sys.exit(0)
    mod = types.ModuleType("solution")
    mod.__dict__.update(sol_ns)
    sys.modules["solution"] = mod
    tns = dict(sol_ns)
    tns["__name__"] = "tests"
    try:
        exec(compile(test_code, "<tests>", "exec"), tns)
    except BaseException as e:
        _fail({"ok": True, "p": 0, "c": 0, "e": "test_load:" + type(e).__name__})
    passed = crashed = 0
    for i, nm in enumerate(t_names):
        fn = None
        if "." in nm:
            cn, mn = nm.split(".", 1)
            cls = tns.get(cn)
            if isinstance(cls, type) and issubclass(cls, unittest.TestCase) and hasattr(cls, mn):
                def _run(c=cls, m=mn):
                    tc = c(m)
                    tc.setUp()
                    try:
                        getattr(tc, m)()
                    finally:
                        tc.tearDown()
                fn = _run
        else:
            cand = tns.get(nm)
            if callable(cand) and cand is not sol_ns.get(nm):
                fn = cand
        if fn is None:
            continue
        sub = os.path.join(root, f"t{i}")
        os.makedirs(sub, exist_ok=True)
        os.chdir(sub)
        try:
            fn()
            passed += 1
        except BaseException as e:
            frames = traceback.extract_tb(e.__traceback__)
            if any(f.filename == "<sol>" for f in frames) and not isinstance(e, AssertionError):
                crashed += 1
        finally:
            os.chdir(root)
            try:
                import matplotlib.pyplot as _plt
                _plt.close("all")
            except Exception:
                pass
    os.chdir(orig)
    if passed < len(t_names):
        _fail({"ok": True, "p": passed, "c": crashed, "e": ""})
'''


def _sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple:
    a = node.args
    pos = [x.arg for x in a.posonlyargs + a.args]
    pdef = set(pos[len(pos) - len(a.defaults) :]) if a.defaults else set()
    kdef = {x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None}
    return (
        isinstance(node, ast.AsyncFunctionDef),
        tuple(x.arg for x in a.posonlyargs),
        tuple(x.arg for x in a.args),
        tuple(x.arg for x in a.kwonlyargs),
        a.vararg.arg if a.vararg else None,
        a.kwarg.arg if a.kwarg else None,
        pdef,
        kdef,
    )


def _sig_matches(exp: tuple, act: tuple) -> bool:
    return exp[:6] == act[:6] and exp[6].issubset(act[6]) and exp[7].issubset(act[7])


def _is_stub(body: list[ast.stmt]) -> bool:
    real = [
        s for i, s in enumerate(body)
        if not (i == 0 and isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
        and not isinstance(s, ast.Pass)
        and not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis)
    ]
    return not real or (len(real) == 1 and isinstance(real[0], ast.Raise) and "NotImplementedError" in ast.dump(real[0]))


def _extract_contract(prompt: str) -> tuple[dict, dict, set[str]]:
    for blk in reversed(_FENCE_RE.findall(prompt)):
        tree = None
        for cand in (blk.strip(), blk.rstrip() + "\n    pass\n"):
            try:
                tree = ast.parse(cand)
                break
            except SyntaxError:
                pass
        if not tree or not any(isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for s in tree.body):
            continue
        funcs, classes, consts = {}, {}, set()
        for s in tree.body:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs[s.name] = _sig(s)
            elif isinstance(s, ast.ClassDef):
                classes[s.name] = {m.name: _sig(m) for m in s.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
            elif isinstance(s, ast.Assign):
                consts.update(t.id for t in s.targets if isinstance(t, ast.Name))
            elif isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and s.value is not None:
                consts.add(s.target.id)
        return funcs, classes, consts
    return {}, {}, set()


def _test_names(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    names = []
    for s in tree.body:
        if isinstance(s, ast.FunctionDef) and s.name.startswith("test_"):
            if len(s.args.posonlyargs) + len(s.args.args) - len(s.args.defaults) == 0:
                names.append(s.name)
        elif isinstance(s, ast.ClassDef) and any("TestCase" in ast.dump(b) for b in s.bases):
            names.extend(f"{s.name}.{m.name}" for m in s.body if isinstance(m, ast.FunctionDef) and m.name.startswith("test_"))
    return names


def _extract_code(text: str, expected: set[str], want_tests: bool = False) -> str:
    blocks = [b.strip() for b in _FENCE_RE.findall(text or "") if b.strip()]
    if len(blocks) <= 1:
        return extract_python_code(text or "").strip()
    for blk in reversed(blocks):
        try:
            tree = ast.parse(blk)
        except SyntaxError:
            continue
        if want_tests and _test_names(blk):
            return blk
        defs = {s.name for s in tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        if not want_tests and expected and (defs & expected):
            return blk
    return extract_python_code(text or "").strip()


def _audit_static(code: str, contract: tuple[dict, dict, set[str]]) -> tuple[bool, bool, bool]:
    if not code.strip():
        return False, False, False
    try:
        tree = ast.parse(code)
        compile(tree, "<sol>", "exec")
    except SyntaxError:
        return False, False, False
    funcs, classes, consts = contract
    top = {s.name: s for s in tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    sig_ok = True
    for fn, exp in funcs.items():
        node = top.get(fn)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not _sig_matches(exp, _sig(node)) or _is_stub(node.body):
            sig_ok = False
    for cn, meths in classes.items():
        node = top.get(cn)
        if not isinstance(node, ast.ClassDef):
            sig_ok = False
            continue
        actual = {m.name: m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for mn, exp in meths.items():
            if mn not in actual or not _sig_matches(exp, _sig(actual[mn])) or _is_stub(actual[mn].body):
                sig_ok = False
    defined = {t.id for s in tree.body if isinstance(s, ast.Assign) for t in s.targets if isinstance(t, ast.Name)}
    defined |= {s.target.id for s in tree.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and s.value is not None}
    return True, sig_ok, consts.issubset(defined)


def _eval_sandbox(code: str, tests: str, tnames: list[str]) -> tuple[bool, int, int, str]:
    runner = f"sol_code = {code!r}\ntest_code = {tests!r}\nt_names = {tnames!r}\n" + _RUNNER_BODY
    ok, err = run_python_sandbox(runner, timeout_sec=10)
    if ok:
        return True, len(tnames), 0, ""
    m = _MARKER_RE.search(err or "")
    if not m:
        return False, 0, 1, (err or "sandbox_error")[-160:]
    try:
        d = json.loads(m.group(1))
        return bool(d.get("ok")), int(d.get("p", 0)), int(d.get("c", 0)), str(d.get("e", ""))
    except json.JSONDecodeError:
        return False, 0, 1, "bad_marker"


class MultiCandidateRankHarness(AgenticHarness):
    """Generates independent candidate solutions and selects the strongest via deterministic and spec checks."""

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name=self.__class__.__name__)
        libs = parse_libs_field(row.libs)
        contract = _extract_contract(row.instruction_prompt)
        expected = set(contract[0]) | set(contract[1])
        try:
            api_ref = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()[:1200]
        except Exception:
            api_ref = ""
        api_block = f"\n\nInstalled library API reference:\n{api_ref}" if api_ref else ""
        spec = row.instruction_prompt.strip()
        prompts = [
            f"{spec}\n\nImplement the exact specification directly, preserving starter imports, signature, defaults, and constants. Return one self-contained ```python ... ``` block.",
            f"{spec}{api_block}\n\nProvide an independent implementation with strict specification compliance: handle empty/zero/degenerate inputs cleanly, raise all explicitly documented exceptions, and match exact return types and starter signatures. Return one ```python ... ``` block.",
            f"{spec}{api_block}\n\nProvide a fresh independent implementation paying close attention to installed library APIs, exact data/plot/coordinate conventions, deterministic seeding order, and starter contract preservation. Return one ```python ... ``` block.",
        ]

        candidates: list[tuple[int, str]] = []
        seen: set[str] = set()
        calls = 0
        for idx, p in enumerate(prompts):
            raw = client.generate(p, usage=trace.usage, max_output_tokens=8192)
            calls += 1
            code = _extract_code(raw, expected)
            if code and code not in seen:
                seen.add(code)
                candidates.append((idx, code))

        static_info = {idx: _audit_static(code, contract) for idx, code in candidates}
        tests, tnames = "", []
        if sum(1 for ok, _, _ in static_info.values() if ok) >= 2 and calls < 4:
            test_prompt = (
                f"{spec}\n\nAvailable libraries: {libs}.\n"
                "Write 5 concise self-contained `def test_*():` functions verifying ONLY explicit requirements above "
                "(normal inputs, return types/shapes/columns/axes, empty/zero/degenerate inputs, and documented exceptions). "
                "Assume starter symbols are already in globals; do NOT redefine them, make live network calls, assert unseeded randomness, or call unittest.main(). "
                "Return one ```python ... ``` block."
            )
            tests = _extract_code(client.generate(test_prompt, usage=trace.usage, max_output_tokens=2048), set(), want_tests=True)
            calls += 1
            tnames = _test_names(tests)

        best_code, best_rank = (candidates[0][1] if candidates else ""), None
        for idx, code in candidates:
            syn_ok, sig_ok, const_ok = static_info[idx]
            load_ok, passed, crashed, err = _eval_sandbox(code, tests, tnames) if syn_ok else (False, 0, 1, "SyntaxError")
            rank = (int(syn_ok), int(load_ok), int(sig_ok), passed, -crashed, int(const_ok), -idx)
            if err:
                trace.error_history.append(f"cand{idx}: syn={syn_ok} load={load_ok} sig={sig_ok} pass={passed}/{len(tnames)} err={err}")
            if best_rank is None or rank > best_rank:
                best_rank, best_code = rank, code

        trace.final_solution = best_code
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace