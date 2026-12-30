import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BAD_IMPORTS = frozenset({"pytest", "nose", "nose2", "hypothesis"})
_SUM_RE = re.compile(r"SUMMARY ran=(\d+) passed=(\d+) crashes=(\d+) fails=(\d+) test_bugs=(\d+)")

_RUNNER = r"""
import os, sys, tempfile, unittest, warnings
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")
_ns = {"__name__": "__solution__"}
exec(compile(_sol_src, "<solution>", "exec"), _ns)
_tns = {"__name__": "__tests__", **{k: v for k, v in _ns.items() if not k.startswith("__")}}
try:
    exec(compile(_test_src, "<tests>", "exec"), _tns)
except Exception as _e:
    sys.stderr.write(f"TEST_LOAD_ERROR: {type(_e).__name__}: {_e}\n"); sys.exit(1)
_classes = [v for k, v in _tns.items() if k not in _ns and isinstance(v, type) and issubclass(v, unittest.TestCase) and v is not unittest.TestCase and getattr(v, "__module__", "") == "__tests__"]
_funcs = [] if _classes else [v for k, v in _tns.items() if k.startswith("test_") and callable(v) and k not in _ns]
_res, _orig, _loader = unittest.TestResult(), os.getcwd(), unittest.TestLoader()
def _run_tmp(obj):
    with tempfile.TemporaryDirectory() as _td:
        os.chdir(_td)
        try: obj.run(_res)
        finally:
            os.chdir(_orig)
            if "matplotlib.pyplot" in sys.modules:
                try: sys.modules["matplotlib.pyplot"].close("all")
                except Exception: pass
for _c in _classes:
    _s = _loader.loadTestsFromTestCase(_c)
    if getattr(_c.setUpClass, "__func__", _c.setUpClass) is not unittest.TestCase.setUpClass.__func__: _run_tmp(_s)
    else:
        for _t in _s: _run_tmp(_t)
for _f in _funcs: _run_tmp(unittest.FunctionTestCase(_f))
_ran = _res.testsRun - len(_res.skipped)
_crashes, _tbugs, _fails = [], [], list(_res.failures)
for _t, _tb in _res.errors:
    if 'File "<solution>"' in _tb: _crashes.append((_t, _tb))
    elif any(x in _tb for x in ("NameError", "ImportError", "ModuleNotFoundError", "SyntaxError")): _tbugs.append((_t, _tb))
    else: _fails.append((_t, _tb))
_passed = max(0, _ran - len(_res.failures) - len(_res.errors))
if _ran < _min_tests and not _crashes:
    sys.stderr.write(f"TEST_LOAD_ERROR: executed={_ran} min={_min_tests}\n"); sys.exit(1)
if _crashes or _fails or _tbugs:
    for _tag, _items in (("SOLUTION_CRASH", _crashes), ("ASSERTION_FAIL", _fails), ("TEST_BUG", _tbugs)):
        for _t, _tb in _items[:2]:
            sys.stderr.write(f"[{_tag}] {_t}\n" + "\n".join(_tb.strip().splitlines()[-12:])[:750] + "\n")
    sys.stderr.write(f"SUMMARY ran={_ran} passed={_passed} crashes={len(_crashes)} fails={len(_fails)} test_bugs={len(_tbugs)}\n")
    sys.exit(1)
"""


class SpecDecomposedVerificationHarness(AgenticHarness):
    """Specification-decomposed drafting, blind contract testing, and regression-safe audit/repair."""

    MAX_CALLS = 4
    TIMEOUT_SEC = 12

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="SpecDecomposedVerificationHarness")
        calls, target = 0, self._extract_target(row.instruction_prompt)
        api_block = self._build_api_block(row)

        def ask(prompt: str) -> str:
            nonlocal calls
            if calls >= self.MAX_CALLS:
                return ""
            calls += 1
            return client.generate(prompt, usage=trace.usage)

        def done(sol: str) -> TaskTrace:
            trace.final_solution, trace.turns_used, trace.latency_sec = sol, calls, round(time.time() - t0, 2)
            return trace

        # Call 1: Specification-decomposed draft (explicit contracts + library semantics + edge cases before code)
        draft_prompt = (
            "Before coding, briefly list a 4-6 bullet SPEC CONTRACT covering: (1) exact signature, return type/arity, and documented exceptions; "
            "(2) exact literal strings, routes, filenames/paths, headers, and record/row counts stated in the spec; "
            "(3) library-native defaults matching the starter imports (e.g., pandas DataFrame/Series methods vs numpy, csv newline=''); "
            "(4) boundary/degenerate inputs (empty, single-element, all-filtered/stopword-only inputs).\n"
            "Then return ONE complete, self-contained ```python ... ``` code block with all required imports.\n\n"
            f"{api_block}TASK SPECIFICATION:\n{row.instruction_prompt}\n"
        )
        best = self._extract_code(ask(draft_prompt), target)
        load_ok, load_err = self._check_load(best, target)
        if not load_ok:
            trace.error_history.append(f"[load] {self._clean(load_err)[:500]}")
            fixed = self._extract_code(ask(
                f"Fix the syntax/import/entrypoint error and return ONE complete ```python ... ``` block.\n\n"
                f"SPEC:\n{row.instruction_prompt}\n\n{api_block}CURRENT:\n```python\n{best}\n```\nERROR:\n{self._clean(load_err)[:1500]}"
            ), target)
            if fixed:
                load_ok, load_err = self._check_load(fixed, target)
                if load_ok or not best:
                    best = fixed
        if not load_ok or calls >= self.MAX_CALLS:
            return done(best)

        # Call 2: Blind black-box contract & edge-case unittest suite (T1)
        fn_note = f"`{target}` is already defined in globals; do NOT redefine it." if target else "The solution is already loaded; do NOT reimplement it."
        t1_prompt = (
            f"First list 3-5 unambiguous, testable spec requirements (exact literals/filenames/row counts/return shapes, library-canonical values, "
            f"documented exceptions, and degenerate/empty/all-filtered edge cases). Then write ONE stdlib `unittest.TestCase` subclass (3-5 fast `test_*` methods) "
            f"in ONE ```python ... ``` block. {fn_note}\n"
            "Rules: stdlib `unittest` ONLY (no pytest), no `unittest.main()`, mock external network/interactive I/O, do NOT assert undocumented details or exceptions.\n\n"
            f"TASK SPECIFICATION:\n{row.instruction_prompt}\n"
        )
        t1 = self._extract_code(ask(t1_prompt))
        t1_ok_ast, t1_n = self._validate_tests(t1, target, min_tests=2)
        if not t1_ok_ast:
            return done(best)

        ok1, raw_err1 = self._run_tests(best, t1, min_tests=2)
        if ok1:
            # Branch A: Passed T1 -> Structured spec-contract audit & counterexample falsification (needs >=2 calls left)
            if calls > self.MAX_CALLS - 2:
                return done(best)
            audit_prompt = (
                "Audit DRAFT SOLUTION line-by-line against TASK SPECIFICATION and INSTALLED SIGNATURES for INDISPUTABLE bugs:\n"
                "1. Unhandled boundary/degenerate inputs (empty data, single-element, stopword-only/all-filtered inputs, zero-division).\n"
                "2. Exact contract mismatches (exact quoted strings/routes/labels, exact file creation & returned paths, exact row/record counts, return types/arity, documented exceptions).\n"
                "3. Library semantic/API mismatches (e.g., pandas .std() ddof=1 vs numpy ddof=0, CSV newline='', installed API signatures).\n"
                f"Write 2-4 concise audit bullets. If NO concrete bug exists, end with `VERIFIED_OK` and NO code block. "
                f"ONLY if an indisputable bug exists, output ONE ```python ... ``` block with a 1-2 test stdlib `unittest.TestCase` exposing it ({fn_note}, no pytest, no unittest.main).\n\n"
                f"TASK SPECIFICATION:\n{row.instruction_prompt}\n\n{api_block}DRAFT SOLUTION:\n```python\n{best[:6000]}\n```\n"
            )
            raw_audit = ask(audit_prompt)
            t2 = self._extract_test_block(raw_audit)
            t2_ok_ast, t2_n = self._validate_tests(t2, target, min_tests=1)
            if not t2_ok_ast:
                return done(best)
            ok2, raw_err2 = self._run_tests(best, t2, min_tests=1)
            err2 = self._clean(raw_err2)
            cls2 = self._classify(err2)
            if ok2 or cls2 == "infra":
                return done(best)
            trace.error_history.append(f"[audit:{cls2}] {err2[:700]}")
            cand = self._repair_once(ask, row.instruction_prompt, api_block, best, t2, err2, target, cls2 == "crash")
            if not cand or cand == best or not self._check_load(cand, target)[0]:
                return done(best)
            if not self._run_tests(cand, t1, min_tests=2)[0]:
                return done(best)
            ok_c2, raw_c2 = self._run_tests(cand, t2, min_tests=1)
            err_c2 = self._clean(raw_c2)
            if ok_c2 or (cls2 == "crash" and self._classify(err_c2) != "infra" and self._score(False, err_c2, t2_n) > self._score(False, err2, t2_n)):
                return done(cand)
            return done(best)

        # Branch B: Failed T1 -> Failure-class-gated, monotonic regression-safe repair
        err1 = self._clean(raw_err1)
        cls1 = self._classify(err1)
        if cls1 == "infra":
            return done(best)
        trace.error_history.append(f"[t1:{cls1}] {err1[:700]}")
        best_score = self._score(False, err1, t1_n)
        cur, cur_err, cur_cls = best, err1, cls1
        max_tries = (self.MAX_CALLS - calls) if cls1 == "crash" else 1
        for _ in range(max_tries):
            if calls >= self.MAX_CALLS:
                break
            cand = self._repair_once(ask, row.instruction_prompt, api_block, cur, t1, cur_err, target, cur_cls == "crash")
            if not cand or cand == cur:
                break
            c_load_ok, c_load_err = self._check_load(cand, target)
            if not c_load_ok:
                cur, cur_err, cur_cls = cand, self._clean(c_load_err), "crash"
                continue
            c_ok, c_raw = self._run_tests(cand, t1, min_tests=2)
            c_err = self._clean(c_raw)
            c_cls = "pass" if c_ok else self._classify(c_err)
            if c_cls == "infra":
                break
            c_score = self._score(c_ok, c_err, t1_n)
            if c_score > best_score:
                best, best_score = cand, c_score
            if c_ok:
                break
            cur, cur_err, cur_cls = cand, c_err, c_cls
            if cur_cls == "assert" and best_score[1] == 1:
                break
        return done(best)

    def _repair_once(self, ask, spec: str, api_block: str, sol: str, tests: str, err: str, target: str | None, is_crash: bool) -> str:
        mode = (
            "The solution crashed or timed out (high-confidence bug). Fix the root cause cleanly while obeying the spec; "
            "ONLY if every failure came from spec-invalid test inputs, end with `KEEP_SOLUTION` and NO code block."
            if is_crash else
            "Assertions failed without crashing. Verify each failing assertion word-for-word against the spec. "
            "If EVERY failure asserts an undocumented detail or test bug, end with `KEEP_SOLUTION` and NO code block; "
            "otherwise fix ONLY the genuine spec violation."
        )
        raw = ask(
            f"{mode}\nBriefly state your diagnosis (2-3 lines), then return ONE complete ```python ... ``` block (or `KEEP_SOLUTION`).\n\n"
            f"TASK SPECIFICATION:\n{spec}\n\n{api_block}CURRENT SOLUTION:\n```python\n{sol}\n```\n\n"
            f"TESTS:\n```python\n{tests}\n```\n\nDIAGNOSTICS:\n```\n{err[:2500]}\n```\n"
        )
        if not _FENCE_RE.search(raw or ""):
            return ""
        return self._extract_code(raw, target)

    @staticmethod
    def _clean(text: str) -> str:
        return _ANSI_RE.sub("", text or "").strip()

    @staticmethod
    def _extract_target(spec: str) -> str | None:
        top = re.findall(r"^def\s+([A-Za-z_]\w*)\s*\(", spec, re.MULTILINE)
        any_fn = top or re.findall(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", spec, re.MULTILINE)
        return any_fn[-1] if any_fn else None

    @staticmethod
    def _extract_code(raw: str, target: str | None = None) -> str:
        blocks = [m.strip() for m in _FENCE_RE.findall(raw or "") if m.strip()]
        if blocks:
            if target:
                pat = re.compile(rf"^\s*def\s+{re.escape(target)}\s*\(", re.MULTILINE)
                for b in reversed(blocks):
                    if pat.search(b):
                        return b
            return blocks[-1]
        return extract_python_code(raw or "").strip()

    @staticmethod
    def _extract_test_block(raw: str) -> str:
        blocks = [m.strip() for m in _FENCE_RE.findall(raw or "") if "def test_" in m]
        return blocks[-1] if blocks else ""

    @staticmethod
    def _build_api_block(row: DataSetRow) -> str:
        if not parse_libs_field(row.libs):
            return ""
        try:
            info = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
        except Exception:
            return ""
        return f"INSTALLED LIBRARY SIGNATURES:\n```\n{info[:1800]}\n```\n\n" if info else ""

    @staticmethod
    def _validate_tests(code: str, target: str | None, min_tests: int) -> tuple[bool, int]:
        if not code:
            return False, 0
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False, 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name.split(".")[0] in _BAD_IMPORTS for a in node.names):
                return False, 0
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in _BAD_IMPORTS:
                return False, 0
        if target:
            if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == target for n in tree.body):
                return False, 0
            if not any(isinstance(n, ast.Name) and n.id == target for n in ast.walk(tree)):
                return False, 0
        tests = {
            n.name for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
            and any(not isinstance(s, ast.Pass) for s in n.body)
        }
        return (len(tests) >= min_tests), len(tests)

    def _check_load(self, code: str, target: str | None) -> tuple[bool, str]:
        if not code.strip():
            return False, "Empty solution"
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"
        chk = f'assert {target!r} in _ns and callable(_ns[{target!r}]), "Missing target"' if target else ""
        script = f'import os, warnings\nos.environ.setdefault("MPLBACKEND","Agg")\nwarnings.filterwarnings("ignore")\n_ns={{"__name__":"__solution__"}}\nexec(compile({code!r},"<solution>","exec"),_ns)\n{chk}\n'
        return run_python_sandbox(script, timeout_sec=self.TIMEOUT_SEC)

    def _run_tests(self, sol: str, tests: str, min_tests: int) -> tuple[bool, str]:
        return run_python_sandbox(f"_sol_src = {sol!r}\n_test_src = {tests!r}\n_min_tests = {int(min_tests)}\n" + _RUNNER, timeout_sec=self.TIMEOUT_SEC)

    @staticmethod
    def _classify(err: str) -> str:
        if not err or "TEST_LOAD_ERROR:" in err:
            return "infra"
        if "TimeoutError" in err or "timed out" in err.lower():
            return "crash"
        m = _SUM_RE.search(err)
        if m:
            _, _, crashes, fails, _ = (int(x) for x in m.groups())
            return "crash" if crashes > 0 else ("assert" if fails > 0 else "infra")
        return "crash" if "[SOLUTION_CRASH]" in err or 'File "<solution>"' in err else ("assert" if "[ASSERTION_FAIL]" in err else "infra")

    @staticmethod
    def _score(ok: bool, err: str, total: int) -> tuple[int, int, int, int]:
        if ok:
            return (1, 1, 0, total)
        if "TimeoutError" in err or "timed out" in err.lower():
            return (0, 0, -(total + 1), 0)
        m = _SUM_RE.search(err)
        if m:
            _, passed, crashes, _, _ = (int(x) for x in m.groups())
            return (0, 0 if crashes > 0 else 1, -crashes, passed)
        is_crash = "[SOLUTION_CRASH]" in err or 'File "<solution>"' in err
        return (0, 0 if is_crash else 1, -1 if is_crash else 0, 0)