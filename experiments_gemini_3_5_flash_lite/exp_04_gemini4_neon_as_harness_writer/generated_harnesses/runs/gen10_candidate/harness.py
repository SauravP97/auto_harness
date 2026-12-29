import ast
import json
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_TRICKY_LIBS = frozenset({
    "sklearn", "matplotlib", "seaborn", "pandas", "scipy", "nltk",
    "statsmodels", "openpyxl", "bs4", "lxml", "sqlite3", "sqlalchemy",
})
_SPEC_SENSITIVE_LIBS = frozenset({"cv2", "shapely", "geopandas"})
_EXC_RE = re.compile(
    r"\b(?:ValueError|TypeError|KeyError|IndexError|FileNotFoundError|ZeroDivisionError|RuntimeError)\b"
)


def _starter_sigs(prompt: str) -> dict[str, tuple[list[str], int] | None]:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", prompt, flags=re.DOTALL | re.I)
    for block in reversed(blocks):
        tree = None
        for suffix in ("", "\n    pass\n", "\n        pass\n"):
            try:
                tree = ast.parse(block.strip() + suffix)
                break
            except SyntaxError:
                pass
        if not tree:
            continue
        found: dict[str, tuple[list[str], int] | None] = {}
        for s in tree.body:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in s.args.posonlyargs + s.args.args + s.args.kwonlyargs]
                n_def = len(s.args.defaults) + sum(d is not None for d in s.args.kw_defaults)
                found[s.name] = (args, n_def)
            elif isinstance(s, ast.ClassDef):
                found[s.name] = None
        if found:
            return found
    return {}


def _audit(code: str, sigs: dict[str, tuple[list[str], int] | None]) -> list[str]:
    if not code or not code.strip():
        return ["Empty solution."]
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError line {e.lineno}: {e.msg}"]
    defs = {s.name: s for s in tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    issues: list[str] = []
    for name, exp in sigs.items():
        node = defs.get(name)
        if node is None:
            issues.append(f"Missing required definition '{name}'.")
            continue
        if exp is not None:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                issues.append(f"'{name}' must be a function.")
                continue
            exp_args, exp_defs = exp
            act_args = [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
            act_defs = len(node.args.defaults) + sum(d is not None for d in node.args.kw_defaults)
            if act_args != exp_args or act_defs < exp_defs:
                issues.append(f"Signature mismatch for '{name}': expected {exp_args} ({exp_defs} defaults).")
            real = [
                st for st in node.body
                if not isinstance(st, ast.Pass)
                and not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, (str, type(Ellipsis))))
            ]
            if not real:
                issues.append(f"Function '{name}' has a stub body.")
    return issues


def _test_names(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    out: list[str] = []
    for s in tree.body:
        if isinstance(s, ast.FunctionDef) and s.name.startswith("test_"):
            if len(s.args.posonlyargs) + len(s.args.args) - len(s.args.defaults) == 0:
                out.append(s.name)
        elif isinstance(s, ast.ClassDef):
            for m in s.body:
                if isinstance(m, ast.FunctionDef) and m.name.startswith("test_"):
                    out.append(f"{s.name}.{m.name}")
    return out


def _sandbox_run(
    solution: str, tests: str = "", names: list[str] | None = None
) -> tuple[bool, list[str], list[dict[str, str]], str]:
    expected = names or []
    runner = (
        "import json,os,sys,tempfile,traceback,unittest\n"
        "try:\n import matplotlib; matplotlib.use('Agg')\n"
        "except Exception: pass\n"
        "def fail(p):\n sys.stderr.write('\\n<<<R>>>'+json.dumps(p)+'<<<E>>>\\n'); sys.exit(1)\n"
        f"sol,tst,names={solution!r},{tests!r},{expected!r}\n"
        "orig=os.getcwd()\n"
        "try:\n"
        " with tempfile.TemporaryDirectory() as root:\n"
        "  os.chdir(root); ns={'__name__':'solution'}\n"
        "  try: exec(compile(sol,'<sol>','exec'),ns)\n"
        "  except BaseException: fail({'err':traceback.format_exc()[-400:],'p':[],'f':[]})\n"
        "  if tst and names:\n"
        "   tns=dict(ns); tns['__name__']='tests'\n"
        "   try: exec(compile(tst,'<tests>','exec'),tns)\n"
        "   except BaseException: fail({'err':'test_load:'+traceback.format_exc()[-300:],'p':[],'f':[]})\n"
        "   p,f=[],[]\n"
        "   for i,n in enumerate(names):\n"
        "    fn=None\n"
        "    if '.' in n:\n"
        "     c,m=n.split('.',1); cls=tns.get(c)\n"
        "     if isinstance(cls,type) and issubclass(cls,unittest.TestCase) and hasattr(cls,m):\n"
        "      def fn(c=cls,m=m):\n"
        "       tc=c(m); tc.setUp()\n"
        "       try: getattr(tc,m)()\n"
        "       finally: tc.tearDown()\n"
        "    else:\n"
        "     cand=tns.get(n)\n"
        "     if callable(cand) and cand is not ns.get(n): fn=cand\n"
        "    if not fn: continue\n"
        "    sub=os.path.join(root,f't{i}'); os.makedirs(sub,exist_ok=True); os.chdir(sub)\n"
        "    try: fn(); p.append(n)\n"
        "    except BaseException as e: f.append({'name':n,'exc':type(e).__name__,'tb':traceback.format_exc()[-240:]})\n"
        "    finally:\n"
        "     os.chdir(root)\n"
        "     try:\n      import matplotlib.pyplot as plt; plt.close('all')\n"
        "     except Exception: pass\n"
        "   if f or len(p)!=len(names): fail({'err':'','p':p,'f':f[:5]})\n"
        "finally:\n"
        " try: os.chdir(orig)\n"
        " except Exception: pass\n"
    )
    ok, out = run_python_sandbox(runner, timeout_sec=10)
    if ok:
        return True, list(expected), [], ""
    m = re.search(r"<<<R>>>(.*?)<<<E>>>", out or "", flags=re.DOTALL)
    if not m:
        return False, [], [], (out or "sandbox failure")[-300:]
    try:
        d = json.loads(m.group(1))
        return False, list(d.get("p", [])), list(d.get("f", [])), str(d.get("err", ""))
    except Exception:
        return False, [], [], (out or "bad payload")[-300:]


def _assess_risk(prompt: str, libs: list[str], code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "repair"
    p_low, lib_set = prompt.lower(), set(libs)
    has_raise = any(isinstance(n, ast.Raise) for n in ast.walk(tree))
    req_excs = set(_EXC_RE.findall(prompt))
    if any(e not in code for e in req_excs) or (re.search(r"\braises?\b", p_low) and not has_raise):
        return "verify"
    if (lib_set & _SPEC_SENSITIVE_LIBS) or (
        re.search(r"\b(seed|random)\b", p_low) and (lib_set & {"numpy", "random", "cv2", "shapely", "geopandas"})
    ):
        return "critique"
    edge_cue = bool(re.search(r"\b(empty|zero|negative|invalid|missing|nan|ax|axes|plot|forecast|predict)\b", p_low))
    if (len(libs) >= 3 and (lib_set & _TRICKY_LIBS)) or ((lib_set & _TRICKY_LIBS) and edge_cue and len(prompt) > 700):
        return "verify"
    return "none"


def _api_docs(row: DataSetRow) -> str:
    try:
        docs = introspect_libs(row.libs, row.instruction_prompt) or ""
        return docs.strip()[:1500]
    except Exception:
        return ""


class AdaptiveComputeHarness(AgenticHarness):
    """Allocates compute dynamically: 1-call fast path when low-risk, targeted intervention otherwise."""

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="AdaptiveComputeHarness")
        libs = parse_libs_field(row.libs)
        sigs = _starter_sigs(row.instruction_prompt)

        draft_prompt = (
            f"{row.instruction_prompt.strip()}\n\n"
            "Requirements: preserve starter imports, signatures, defaults, and constants; handle explicit "
            "edge cases (empty/zero/invalid inputs and documented exceptions); match exact RNG/seed, "
            "library API, and return-type specifications without unrequested behavior.\n"
            "Return ONLY one complete, self-contained ```python ... ``` block."
        )
        draft = extract_python_code(client.generate(draft_prompt, usage=trace.usage, max_output_tokens=8192)).strip()
        calls = 1

        defects = _audit(draft, sigs)
        load_ok, _, _, load_err = _sandbox_run(draft) if not any(d.startswith(("Syntax", "Empty")) for d in defects) else (False, [], [], "")

        # Intervention 1: Hard static or load defect -> API lookup + targeted repair.
        if defects or not load_ok:
            trace.error_history.extend(defects + ([f"LoadError: {load_err}"] if load_err else []))
            api_ref = _api_docs(row)
            rep_prompt = (
                f"Fix ONLY the concrete error(s) below while preserving the specification.\n\n"
                f"SPECIFICATION:\n{row.instruction_prompt.strip()}\n\n"
                f"CURRENT CODE:\n```python\n{draft}\n```\n\n"
                f"ERRORS:\n{'; '.join(defects)} {load_err}\n\n"
                + (f"INSTALLED API REFERENCE:\n{api_ref}\n\n" if api_ref else "")
                + "Return ONLY one complete ```python ... ``` block."
            )
            rep = extract_python_code(client.generate(rep_prompt, usage=trace.usage, max_output_tokens=8192)).strip()
            calls += 1
            rep_def = _audit(rep, sigs)
            rep_ok = bool(rep) and not any(d.startswith(("Syntax", "Empty")) for d in rep_def) and _sandbox_run(rep)[0]
            if rep and ((rep_ok and (not load_ok or len(rep_def) < len(defects))) or (not load_ok and len(rep_def) < len(defects))):
                draft = rep
        else:
            risk = _assess_risk(row.instruction_prompt, libs, draft)
            # Intervention 2: Subtle spec/RNG/geometry/CV risk -> API lookup + independent critique.
            if risk == "critique":
                api_ref = _api_docs(row)
                crit_prompt = (
                    "Audit the solution strictly against the specification for concrete bugs: exact RNG/seed "
                    "API and call order, coordinate/channel/dtype conventions, edge cases (empty/zero/invalid), "
                    "documented exceptions, and installed library APIs.\n\n"
                    f"SPECIFICATION:\n{row.instruction_prompt.strip()}\n\n"
                    f"CANDIDATE:\n```python\n{draft}\n```\n\n"
                    + (f"INSTALLED API REFERENCE:\n{api_ref}\n\n" if api_ref else "")
                    + "If no unambiguous spec violation exists, reply ONLY `VERDICT: OK`.\n"
                    "Otherwise reply `VERDICT: FIX` followed by ONE complete, minimally modified ```python ... ``` block."
                )
                raw = client.generate(crit_prompt, usage=trace.usage, max_output_tokens=8192)
                calls += 1
                if re.search(r"VERDICT\s*:\s*FIX", raw, flags=re.I):
                    cand = extract_python_code(raw).strip()
                    if cand and not _audit(cand, sigs) and _sandbox_run(cand)[0]:
                        draft = cand
            # Intervention 3: Behavioral/exception/edge-case risk -> verification + non-regressing repair.
            elif risk == "verify":
                test_prompt = (
                    f"{row.instruction_prompt.strip()}\n\nAvailable libraries: {libs}.\n"
                    "Write 4-5 concise `def test_*():` functions verifying: (1) basic valid input, "
                    "(2) specified return types/shapes/columns/axes, (3) empty/zero/degenerate inputs, "
                    "and (4) explicitly required exceptions. Assume starter symbols are in globals; "
                    "no network calls, no unittest.main(), no assertions on unseeded random values.\n"
                    "Return ONLY one ```python ... ``` block."
                )
                tests = extract_python_code(client.generate(test_prompt, usage=trace.usage, max_output_tokens=2048)).strip()
                calls += 1
                tnames = _test_names(tests)
                if tnames:
                    ok, passed, failed, err = _sandbox_run(draft, tests, tnames)
                    if not ok and failed and not err:
                        trace.error_history.append(f"Verify failed: {json.dumps(failed)[:400]}")
                        api_ref = _api_docs(row)
                        fix_prompt = (
                            "Inspect the failing self-tests conservatively against the specification.\n"
                            "If failures are due to flawed/over-strict tests, reply ONLY `KEEP_DRAFT`.\n"
                            "Otherwise fix ONLY confirmed spec/API defects without breaking passing tests.\n\n"
                            f"SPECIFICATION:\n{row.instruction_prompt.strip()}\n\n"
                            f"SOLUTION:\n```python\n{draft}\n```\n\n"
                            f"PASSING TESTS: {passed}\nFAILURES:\n{json.dumps(failed, indent=2)[:1400]}\n\n"
                            + (f"INSTALLED API REFERENCE:\n{api_ref}\n\n" if api_ref else "")
                            + "Return `KEEP_DRAFT` or ONE complete ```python ... ``` block."
                        )
                        raw_rep = client.generate(fix_prompt, usage=trace.usage, max_output_tokens=8192)
                        calls += 1
                        if raw_rep and "KEEP_DRAFT" not in raw_rep:
                            rep = extract_python_code(raw_rep).strip()
                            if rep and not _audit(rep, sigs):
                                r_ok, r_pass, _, r_err = _sandbox_run(rep, tests, tnames)
                                if not r_err and set(passed).issubset(set(r_pass)) and (r_ok or len(r_pass) > len(passed)):
                                    draft = rep

        trace.final_solution = draft
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace