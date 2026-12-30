import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_FENCED_PY = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_FORBIDDEN = frozenset({"pytest", "nose", "nose2", "hypothesis"})

_RUNNER = r"""
import os, sys, tempfile, unittest, warnings
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")
_sol_ns = {"__name__": "__solution__"}
exec(compile(_sol_src, "<solution>", "exec"), _sol_ns)
_test_ns = {"__name__": "__tests__", **{k: v for k, v in _sol_ns.items() if not k.startswith("__")}}
try:
    exec(compile(_test_src, "<tests>", "exec"), _test_ns)
except BaseException as _e:
    sys.stderr.write(f"TEST_LOAD_ERROR: {type(_e).__name__}: {_e}\n")
    sys.exit(2)
_loader, _cases = unittest.defaultTestLoader, []
for _n, _o in list(_test_ns.items()):
    if (
        _n not in _sol_ns
        and isinstance(_o, type)
        and issubclass(_o, unittest.TestCase)
        and _o is not unittest.TestCase
        and getattr(_o, "__module__", "") == "__tests__"
    ):
        _cases.extend(_loader.loadTestsFromTestCase(_o))
if not _cases:
    _cases = [unittest.FunctionTestCase(_o) for _n, _o in _test_ns.items() if _n.startswith("test_") and callable(_o) and _n not in _sol_ns]
if not _cases:
    sys.stderr.write("TEST_LOAD_ERROR: No tests found\n")
    sys.exit(2)
_orig, _ran, _passed, _crashes, _asserts, _bugs, _logs = os.getcwd(), 0, 0, 0, 0, 0, []
for _c in _cases:
    with tempfile.TemporaryDirectory() as _td:
        os.chdir(_td)
        _r = unittest.TestResult()
        try:
            unittest.TestSuite([_c]).run(_r)
        finally:
            os.chdir(_orig)
            if "matplotlib.pyplot" in sys.modules:
                try:
                    sys.modules["matplotlib.pyplot"].close("all")
                except Exception:
                    pass
    if _r.skipped and not _r.errors and not _r.failures:
        continue
    _ran += 1
    if not _r.errors and not _r.failures:
        _passed += 1
        continue
    for _is_fail, _items in ((False, _r.errors), (True, _r.failures)):
        for _t, _tb in _items:
            if 'File "<solution>"' in _tb:
                _crashes += 1
                _tag = "SOLUTION_CRASH"
            elif _is_fail:
                _asserts += 1
                _tag = "ASSERTION_FAIL"
            else:
                _bugs += 1
                _tag = "TEST_BUG"
            _logs.append(f"[{_tag}] {_t}\n{_tb[-700:]}")
if _ran == 0:
    sys.stderr.write("TEST_LOAD_ERROR: All tests skipped\n")
    sys.exit(2)
if _logs:
    sys.stderr.write("\n".join(_logs[:3]) + f"\nSUMMARY: passed={_passed} ran={_ran} crashes={_crashes} asserts={_asserts} bugs={_bugs}\n")
    sys.exit(1)
"""


class SpecContractHarness(AgenticHarness):
    """Spec-contract decomposition with independent testing and falsification."""

    MAX_CALLS = 4
    TIMEOUT = 12

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SpecContractHarness",
            usage=TokenUsage(),
        )
        calls = 0
        target = self._extract_target(row.instruction_prompt)
        api_block = self._build_api_block(row)

        def ask(prompt: str) -> str:
            nonlocal calls
            if calls >= self.MAX_CALLS:
                return ""
            calls += 1
            return client.generate(prompt, usage=trace.usage)

        def finish(code: str) -> TaskTrace:
            trace.final_solution = code
            trace.turns_used = calls
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        # Call 1: Spec-decomposed draft grounded in installed API signatures
        draft_prompt = (
            "First, write a brief 4-6 bullet `SPEC CONTRACT:` identifying:\n"
            "- Exact inputs, side effects (created/returned file paths, CSV newline/row counts)\n"
            "- Exact return types/structures, literal strings, routes, titles, and labels\n"
            "- Primary library conventions/defaults (e.g. pandas DataFrame `.std()` ddof=1 vs `np.std` ddof=0)\n"
            "- Degenerate/boundary inputs (empty data, all-stopword/empty-vocab text) and explicitly documented exceptions\n"
            "Then return ONE complete, self-contained ```python ... ``` block.\n\n"
            f"{api_block}TASK SPECIFICATION:\n{row.instruction_prompt}\n"
        )
        best = self._extract_code(ask(draft_prompt), target)

        # Free syntax/import/entrypoint check; repair once if broken
        load_ok, load_err = self._check_load(best, target)
        if not load_ok:
            trace.error_history.append(f"[load] {self._clean(load_err)[:600]}")
            if calls < self.MAX_CALLS:
                fixed = self._extract_code(
                    ask(self._repair_prompt(row.instruction_prompt, api_block, best, "", load_err, True)),
                    target,
                )
                if fixed:
                    ok2, err2 = self._check_load(fixed, target)
                    if ok2:
                        best, load_ok = fixed, True
                    else:
                        trace.error_history.append(f"[load_fix] {self._clean(err2)[:600]}")
                        best = best or fixed
        if not load_ok or calls >= self.MAX_CALLS:
            return finish(best)

        # Call 2: Independent black-box contract & edge-case unittest suite (T1)
        t1 = extract_python_code(ask(self._test_prompt(row.instruction_prompt, target))).strip()
        if not self._validate_tests(t1, target):
            return finish(best)
        t1_ok, t1_err = self._run_tests(best, t1)
        t1_status, best_score = self._parse_metrics(t1_ok, t1_err)

        # Branch A: Passed T1 -> contract falsification audit + dual-suite gated repair
        if t1_ok:
            if calls > self.MAX_CALLS - 2:
                return finish(best)
            raw_audit = ask(self._audit_prompt(row.instruction_prompt, api_block, best, target))
            if self._is_token(raw_audit, "VERIFIED_OK"):
                return finish(best)
            t2 = extract_python_code(raw_audit).strip()
            if not self._validate_tests(t2, target):
                return finish(best)
            t2_ok, t2_err = self._run_tests(best, t2)
            t2_status, base_t2_score = self._parse_metrics(t2_ok, t2_err)
            if t2_ok or t2_status == "infra" or calls >= self.MAX_CALLS:
                return finish(best)
            trace.error_history.append(f"[audit:{t2_status}] {self._clean(t2_err)[:800]}")
            raw_fix = ask(self._repair_prompt(row.instruction_prompt, api_block, best, t2, t2_err, t2_status == "crash"))
            if self._is_token(raw_fix, "KEEP_SOLUTION"):
                return finish(best)
            cand = self._extract_code(raw_fix, target)
            if cand and cand != best and self._check_load(cand, target)[0]:
                if self._run_tests(cand, t1)[0]:
                    c2_ok, c2_err = self._run_tests(cand, t2)
                    c2_status, c2_score = self._parse_metrics(c2_ok, c2_err)
                    if c2_ok or (t2_status == "crash" and c2_status != "infra" and c2_score > base_t2_score):
                        best = cand
            return finish(best)

        # Branch B: Failed T1 -> failure-gated monotonic repair
        if t1_status == "infra":
            trace.error_history.append(f"[t1_infra] {self._clean(t1_err)[:600]}")
            return finish(best)
        trace.error_history.append(f"[t1:{t1_status}] {self._clean(t1_err)[:800]}")
        cur, cur_err, cur_status = best, t1_err, t1_status
        max_tries = self.MAX_CALLS - calls if cur_status == "crash" else 1
        for _ in range(max_tries):
            if calls >= self.MAX_CALLS:
                break
            raw_fix = ask(self._repair_prompt(row.instruction_prompt, api_block, cur, t1, cur_err, cur_status == "crash"))
            if self._is_token(raw_fix, "KEEP_SOLUTION"):
                break
            cand = self._extract_code(raw_fix, target)
            if not cand or cand == cur:
                break
            c_load, c_lerr = self._check_load(cand, target)
            if not c_load:
                cur, cur_err, cur_status = cand, c_lerr, "crash"
                continue
            c_ok, c_err = self._run_tests(cand, t1)
            c_status, c_score = self._parse_metrics(c_ok, c_err)
            if c_status == "infra":
                break
            if c_score > best_score:
                best, best_score = cand, c_score
            if c_ok:
                break
            trace.error_history.append(f"[fix:{c_status}] {self._clean(c_err)[:800]}")
            cur, cur_err, cur_status = cand, c_err, c_status
        return finish(best)

    @staticmethod
    def _clean(text: str) -> str:
        return _ANSI.sub("", text or "").strip()

    @staticmethod
    def _is_token(raw: str, token: str) -> bool:
        s = (raw or "").strip()
        return (not s) or (token in s and "def " not in s and "class " not in s)

    @staticmethod
    def _extract_target(prompt: str) -> str | None:
        top = re.findall(r"^def\s+([A-Za-z_]\w*)\s*\(", prompt, re.MULTILINE)
        any_fn = top or re.findall(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", prompt, re.MULTILINE)
        return any_fn[-1] if any_fn else None

    @staticmethod
    def _extract_code(raw: str, target: str | None) -> str:
        blocks = [m.strip() for m in _FENCED_PY.findall(raw or "") if m.strip()]
        if blocks:
            if target:
                pat = re.compile(rf"^\s*def\s+{re.escape(target)}\s*\(", re.MULTILINE)
                for b in reversed(blocks):
                    if pat.search(b):
                        return b
            return blocks[-1]
        return extract_python_code(raw or "").strip()

    @staticmethod
    def _build_api_block(row: DataSetRow) -> str:
        if not parse_libs_field(row.libs):
            return ""
        try:
            info = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
        except Exception:
            return ""
        if not info:
            return ""
        return f"INSTALLED LIBRARY SIGNATURES:\n```\n{info[:1800]}\n```\n\n"

    @staticmethod
    def _validate_tests(code: str, target: str | None) -> bool:
        if not code:
            return False
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        for n in ast.walk(tree):
            if isinstance(n, ast.Import) and any(a.name.split(".")[0] in _FORBIDDEN for a in n.names):
                return False
            if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] in _FORBIDDEN:
                return False
        if target:
            if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == target for n in tree.body):
                return False
            if not any(isinstance(n, ast.Name) and n.id == target for n in ast.walk(tree)):
                return False
        return any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in ast.walk(tree))

    def _check_load(self, code: str, target: str | None) -> tuple[bool, str]:
        if not code.strip():
            return False, "Empty solution"
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"
        chk = f'assert {target!r} in _ns and callable(_ns[{target!r}])' if target else ""
        script = (
            'import os, warnings\nos.environ.setdefault("MPLBACKEND", "Agg")\nwarnings.filterwarnings("ignore")\n'
            f'_ns = {{"__name__": "__solution__"}}\nexec(compile({code!r}, "<solution>", "exec"), _ns)\n{chk}\n'
        )
        return run_python_sandbox(script, timeout_sec=self.TIMEOUT)

    def _run_tests(self, code: str, tests: str) -> tuple[bool, str]:
        return run_python_sandbox(f"_sol_src = {code!r}\n_test_src = {tests!r}\n" + _RUNNER, timeout_sec=self.TIMEOUT)

    @classmethod
    def _parse_metrics(cls, ok: bool, err: str) -> tuple[str, tuple[int, int, int, int]]:
        if ok:
            return "pass", (1, 1, 0, 10**6)
        clean = cls._clean(err)
        if "TEST_LOAD_ERROR:" in clean:
            return "infra", (0, 0, -10**6, 0)
        if "TimeoutError" in clean or "timed out" in clean.lower():
            return "crash", (0, 0, -999, 0)
        m = re.search(r"SUMMARY: passed=(\d+) ran=(\d+) crashes=(\d+) asserts=(\d+) bugs=(\d+)", clean)
        if m:
            passed, _, crashes, asserts, _ = (int(x) for x in m.groups())
            if crashes > 0:
                return "crash", (0, 0, -crashes, passed)
            if asserts > 0:
                return "assert", (0, 1, 0, passed)
            return "infra", (0, 0, -10**6, 0)
        return ("crash", (0, 0, -1, 0)) if 'File "<solution>"' in clean else ("infra", (0, 0, -10**6, 0))

    @staticmethod
    def _test_prompt(spec: str, target: str | None) -> str:
        note = f"`{target}` is already defined globally; do NOT redefine it." if target else "The solution is already loaded."
        return (
            f"Write ONE stdlib `unittest.TestCase` subclass (3-5 fast `test_*` methods, no `pytest`, no `unittest.main()`). {note}\n"
            "Verify ONLY explicit spec contracts:\n"
            "1. Exact return types/structures, exact counts/rows, created file paths/existence, literal strings/routes/labels, and primary library semantics.\n"
            "2. Degenerate/boundary inputs (empty lists/DataFrames, all-stopword/empty-vocab text, single-element cases).\n"
            "3. Explicitly documented exceptions ONLY. Mock external network/SMTP calls; never assert undocumented details.\n"
            f"Return ONLY one ```python ... ``` block.\n\nTASK SPECIFICATION:\n{spec}\n"
        )

    @staticmethod
    def _audit_prompt(spec: str, api_block: str, draft: str, target: str | None) -> str:
        note = f"`{target}` is already defined globally; do NOT redefine it." if target else "The solution is already loaded."
        return (
            "Audit DRAFT against TASK SPECIFICATION for INDISPUTABLE, CONCRETE BUGS ONLY:\n"
            "- Off-by-one row/item counts, extra blank CSV rows, or wrong created/returned file path\n"
            "- Exact literal string, route, label, title, or return-type contract violations\n"
            "- Library default mismatches (e.g. `np.std` ddof=0 instead of pandas `.std()` ddof=1)\n"
            "- Unhandled empty/degenerate/all-stopword inputs or incompatible installed API calls\n"
            "If NO indisputable bug exists, reply with ONLY: VERIFIED_OK\n"
            f"Otherwise return ONLY one ```python ... ``` block with 1-2 fast stdlib `unittest.TestCase` `test_*` methods (no `pytest`, no `unittest.main()`) that fail on DRAFT. {note}\n\n"
            f"{api_block}TASK SPECIFICATION:\n{spec}\n\nDRAFT:\n```python\n{draft[:5500]}\n```\n"
        )

    @staticmethod
    def _repair_prompt(spec: str, api_block: str, sol: str, tests: str, err: str, is_crash: bool) -> str:
        rule = (
            "Fix the runtime crash/load error cleanly while preserving all spec contracts. Reply `KEEP_SOLUTION` ONLY if the test passed clearly spec-invalid arguments."
            if is_crash
            else "Check failing assertions word-for-word against the spec. Reply ONLY `KEEP_SOLUTION` if every failure asserts an undocumented detail; otherwise fix ONLY the genuine spec violation."
        )
        t_block = f"TESTS:\n```python\n{tests}\n```\n\n" if tests else ""
        return (
            f"{rule}\nReturn ONLY `KEEP_SOLUTION` or one complete ```python ... ``` block.\n\n"
            f"{api_block}TASK SPECIFICATION:\n{spec}\n\nCURRENT SOLUTION:\n```python\n{sol}\n```\n\n"
            f"{t_block}FAILURE OUTPUT:\n```\n{err[:2400]}\n```\n"
        )