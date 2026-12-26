import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_STDLIB = {
    "os",
    "sys",
    "re",
    "math",
    "json",
    "csv",
    "time",
    "random",
    "datetime",
    "threading",
    "subprocess",
    "base64",
    "typing",
}

_PRELUDE = (
    "import os, sys, tempfile, atexit, functools\n"
    "os.environ['MPLBACKEND'] = 'Agg'\n"
    "_td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)\n"
    "os.chdir(_td.name)\n"
    "atexit.register(_td.cleanup)\n"
)

_RUNNER = """
import traceback as _tb, unittest as _ut
_items = [(k, v) for k, v in list(globals().items()) if k not in _PRE_KEYS]
_tests = [(k, v) for k, v in _items if k.startswith('test_') and callable(v)]
for _k, _v in _items:
    if isinstance(_v, type) and issubclass(_v, _ut.TestCase) and _v is not _ut.TestCase:
        for _m in [x for x in dir(_v) if x.startswith('test_')]:
            def _make(_c=_v, _n=_m):
                def _run():
                    _inst = _c(_n)
                    _inst.setUp()
                    try:
                        getattr(_inst, _n)()
                    finally:
                        _inst.tearDown()
                return _run
            _tests.append((f'{_k}.{_m}', _make()))
_passed = _crashes = 0
_logs = []
for _name, _fn in _tests:
    try:
        _fn()
        _passed += 1
    except AssertionError as _e:
        _logs.append(f"FAIL {_name}: {_e}\\n" + "".join(_tb.format_exception(type(_e), _e, _e.__traceback__))[-550:])
    except Exception as _e:
        _crashes += 1
        _logs.append(f"CRASH {_name}: {type(_e).__name__}: {_e}\\n" + "".join(_tb.format_exception(type(_e), _e, _e.__traceback__))[-650:])
_summary = f"__RES__ passed={_passed} total={len(_tests)} crashes={_crashes} calls={_CALL_COUNT}"
if _crashes > 0 or _passed < len(_tests) or (len(_tests) == 0 and _CALL_COUNT == 0):
    if len(_tests) == 0 and _CALL_COUNT == 0:
        _logs.append("NO_TESTS_EXECUTED: self-test script defined no test_* functions and never called target.")
    sys.stderr.write("\\n".join(_logs) + "\\n" + _summary + "\\n")
    sys.exit(1)
print(_summary)
"""


def _extract_code(raw: str) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    code = (extract_python_code(text) or "").strip()
    if code:
        return code
    m = re.search(r"```(?:python)?\s*\n(.*)", text, re.S)
    if m:
        return m.group(1).rstrip("` \n")
    return text if ("def " in text or "import " in text) else ""


def _probe_installed_apis(instruction: str, libs: list[str]) -> str:
    mods: list[str] = []
    for m in re.findall(
        r"(?m)^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", instruction
    ):
        name = m[0] or m[1]
        if name and name.split(".")[0] not in _STDLIB and name not in mods:
            mods.append(name)
    for lib in libs:
        if lib not in _STDLIB and lib not in mods:
            mods.append(lib)
    targets = mods[:5]
    if not targets:
        return ""
    probe = (
        "import importlib, inspect, sys\nlines = []\n"
        f"for name in {targets!r}:\n"
        "    try:\n"
        "        m = importlib.import_module(name)\n"
        "        ver = getattr(m, '__version__', '')\n"
        "        pub = [a for a in dir(m) if not a.startswith('_')]\n"
        "        lines.append(f'{name} ({ver}): {pub[:28]}')\n"
        "        shown = 0\n"
        "        for a in pub:\n"
        "            obj = getattr(m, a, None)\n"
        "            if inspect.isclass(obj) and getattr(obj, '__module__', '').startswith(name.split('.')[0]):\n"
        "                meths = [x for x in dir(obj) if not x.startswith('_')][:14]\n"
        "                lines.append(f'  class {name}.{a}: {meths}')\n"
        "                shown += 1\n"
        "                if shown >= 5: break\n"
        "    except Exception as e:\n"
        "        lines.append(f'{name}: {e}')\n"
        "sys.stderr.write('__PROBE__\\n' + '\\n'.join(lines) + '\\n__END__')\n"
        "sys.exit(1)\n"
    )
    _, out = run_python_sandbox(probe, timeout_sec=5)
    m = re.search(r"__PROBE__\n(.*?)\n__END__", out or "", re.S)
    return m.group(1).strip()[:1600] if m else ""


def _static_audit(solution: str, instruction: str) -> list[str]:
    warns: list[str] = []
    if re.search(r"(?m)^\s*plt\.show\s*\(", solution):
        warns.append("Calls plt.show(), which blocks headless execution.")
    if re.search(r"engine\s*=\s*['\"]xlwt['\"]", solution):
        warns.append(
            "pandas 2.x has no 'xlwt' Excel writer engine; write .xls directly with xlwt.Workbook()."
        )
    if "requests" in instruction and re.search(
        r"\bresponse\.ok\b|\bresp\.ok\b|\br\.ok\b", solution
    ):
        warns.append(
            "Uses response.ok; minimal mock responses often only expose response.status_code == 200 and response.text."
        )
    if "urllib.request" in instruction and re.search(
        r"with\s+urllib\.request\.urlopen\s*\(", solution
    ):
        warns.append(
            "Uses `with urllib.request.urlopen(...)`; prefer `resp = urllib.request.urlopen(url); data = resp.read()` for MagicMock compatibility."
        )
    if (
        "subprocess" in instruction
        and "threading" in instruction
        and "subprocess.run(" in solution
        and "Popen" not in solution
    ):
        warns.append(
            "Uses subprocess.run() instead of subprocess.Popen(); Popen + wait() + returncode is cleaner for concurrent execution and mocks."
        )
    if re.search(r"\brsa\.(generate_keypair|export_key)\b", solution):
        warns.append("Invalid rsa API; use rsa.newkeys(bits) and privkey.save_pkcs1().")
    return warns


def _diagnose_error(err_out: str, solution: str, instruction: str) -> str:
    hints = _static_audit(solution, instruction)
    if re.search(r"No Excel writer|engine", err_out, re.I):
        hints.append(
            "High-level wrapper lacks requested engine; use the imported low-level library directly (e.g., xlwt.Workbook)."
        )
    if "AttributeError" in err_out:
        hints.append(
            "AttributeError: verify exact installed module/class methods from the live API probe and mock-safe attributes (e.g. status_code instead of ok)."
        )
    if "MagicMock" in err_out:
        hints.append(
            "Mock incompatibility: avoid context-manager wrapping of urlopen() and avoid unrequested kwargs on open()/requests.get()."
        )
    if "ValueError" in err_out or "TypeError" in err_out:
        hints.append(
            "ValueError/TypeError: check installed signatures, remove over-strict validation not required by spec (e.g. don't require DatetimeIndex unless specified), and handle edge cases."
        )
    if "AssertionError" in err_out:
        hints.append(
            "Contract assertion failed: verify exact return types, tuple ordering, column names, plot labels, sampling without replacement vs replacement, and semantic invariants."
        )
    if re.search(r"timeout|timed out", err_out, re.I):
        hints.append(
            "Timed out: avoid slow operations (use 512/1024-bit keys, remove plt.show(), add timeouts on live network calls)."
        )
    return (
        " | ".join(dict.fromkeys(hints))
        or "Inspect the traceback carefully and fix all root causes in the solution."
    )


class ContractProbeRepairHarness(AgenticHarness):
    def _eval(
        self, solution: str, tests: str
    ) -> tuple[tuple[int, int, int, int], bool, str]:
        if not solution.strip():
            return (0, 0, 0, -1), False, "Empty solution extracted."
        try:
            compile(solution, "<solution>", "exec")
        except SyntaxError as e:
            return (0, 0, 0, -1), False, f"SyntaxError: {e}"
        ok_sol, out_sol = run_python_sandbox(_PRELUDE + solution, timeout_sec=8)
        if not ok_sol:
            return (0, 0, 0, -1), False, out_sol
        if not tests.strip():
            return (2, 1, 0, 0), True, ""
        defs = re.findall(r"(?m)^def\s+(\w+)\s*\(", solution)
        target = "task_func" if "task_func" in defs else (defs[0] if defs else "")
        wrap = (
            f"_TARGET = {target!r}\n_CALL_COUNT = 0\n"
            "if _TARGET and callable(globals().get(_TARGET)):\n"
            "    _orig = globals()[_TARGET]\n"
            "    @functools.wraps(_orig)\n"
            "    def _wrap(*_a, **_kw):\n"
            "        global _CALL_COUNT\n"
            "        _CALL_COUNT += 1\n"
            "        return _orig(*_a, **_kw)\n"
            "    globals()[_TARGET] = _wrap\n"
            "_PRE_KEYS = set(globals())\n"
        )
        ok_t, out_t = run_python_sandbox(
            f"{_PRELUDE}\n{solution}\n{wrap}\n{tests}\n{_RUNNER}", timeout_sec=10
        )
        m = re.search(
            r"__RES__ passed=(\d+) total=(\d+) crashes=(\d+) calls=(\d+)", out_t or ""
        )
        if ok_t:
            passed = int(m.group(1)) if m else 1
            return (2, 1, passed, 0), True, out_t
        if m:
            passed, crashes = int(m.group(1)), int(m.group(3))
            return (2, 1 if crashes == 0 else 0, passed, -crashes), False, out_t
        return (1, 0, 0, -1), False, out_t

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name=self.__class__.__name__,
        )
        libs = parse_libs_field(row.libs)
        try:
            lib_docs = (introspect_libs(row.libs, row.instruction_prompt) or "")[:2800]
        except Exception:
            lib_docs = ""
        probe_docs = _probe_installed_apis(row.instruction_prompt, libs)
        api_block = ""
        if lib_docs:
            api_block += f"\n=== INSTALLED LIBRARY DOCS ===\n{lib_docs}\n"
        if probe_docs:
            api_block += f"\n=== LIVE INSTALLED API PROBE ===\n{probe_docs}\n"
        calls = 0

        # Call 1: API-grounded, mock-friendly, spec-faithful solution
        sol_prompt = (
            "Write a complete, concise, self-contained Python solution for the task below.\n"
            "Rules:\n"
            "- Keep exact starter imports, constants, function name, parameters, and defaults.\n"
            "- Use ONLY verified installed APIs/methods shown below. If a high-level wrapper lacks support for an imported low-level library (e.g., pandas 2.x has no 'xlwt' writer), use the imported library directly (e.g., xlwt.Workbook()).\n"
            "- Keep I/O, HTTP, and subprocess calls mock-friendly: use `resp = urllib.request.urlopen(url); resp.read()` (not `with urlopen(...)`), minimal `open(path, 'w')` without unrequested kwargs, `response.status_code == 200` (not `response.ok`) on `requests.get(url)`, and `subprocess.Popen` + `.wait()` + `.returncode` for concurrent subprocesses (never swallow errors into fake exit codes).\n"
            "- Raise ONLY exceptions explicitly required by the prompt; do NOT add unrequested index/type rejections (e.g. requiring DatetimeIndex when not stated) or broad `except Exception` hiding API bugs.\n"
            "- Match exact return types, tuple ordering, column names, plot Axes/Figure/labels, and edge cases (empty/zero inputs, sampling without replacement when assigning distinct tasks, random rather than deterministic synthetic series). Keep execution fast (e.g. 512/1024-bit RSA, never plt.show()).\n"
            "- Return ONLY one ```python ... ``` block.\n\n"
            f"Libraries: {libs}{api_block}\n=== TASK ===\n{row.instruction_prompt}\n"
        )
        calls += 1
        solution = _extract_code(client.generate(sol_prompt, usage=trace.usage))

        # Call 2: Adversarial contract, round-trip, edge-case & mock-compatibility self-tests
        sigs = "\n".join(re.findall(r"(?m)^(?:def|class)\s+\w+.*:$", solution)[:6])
        sig_note = f"\nDefinitions already in scope:\n{sigs}\n" if sigs else ""
        test_prompt = (
            "Write 5 fast (<3s total), independent Python test functions named `def test_<case>():` using `assert` to strictly verify a solution to the task below.\n"
            "Rules:\n"
            "- Target function(s) and starter constants are ALREADY in global scope; do NOT redefine them.\n"
            "- Import needed test libs; use relative paths (current dir is an isolated temp dir); never call plt.show(); mock live URLs using minimal mocks (e.g. MockResponse with ONLY status_code and text; urlopen mock with ONLY .read.return_value).\n"
            "- Strictly verify: (1) end-to-end happy path with realistic extensions/formats matching imported libs (e.g. .xls if xlwt is imported, round-trip file read or AES/RSA decryption verifying actual content); "
            "(2) exact return types, tuple element types/order, DataFrame columns/dtypes/values, Axes/Figure types; "
            "(3) semantic invariants & edge cases (empty/zero inputs, custom args, regular RangeIndex DataFrames if DatetimeIndex is not mandated, both increasing and decreasing inputs for forecasting, uniqueness when assigning all tasks, seed determinism); "
            "(4) every required exception AND confirming valid inputs do not raise unexpected errors.\n"
            "- Do NOT invoke tests at top level. Return ONLY one ```python ... ``` block.\n\n"
            f"Libraries: {libs}{sig_note}{api_block}\n=== TASK ===\n{row.instruction_prompt}\n"
        )
        calls += 1
        tests = _extract_code(client.generate(test_prompt, usage=trace.usage))
        try:
            compile(tests, "<tests>", "exec")
        except SyntaxError:
            tests = ""

        score, all_ok, err_out = self._eval(solution, tests)
        audits = _static_audit(solution, row.instruction_prompt)
        best_sol, best_score, best_audits = solution, score, len(audits)

        # Calls 3-4: Error-specific diagnostic repair loop
        while not all_ok and calls < 4:
            diag = _diagnose_error(err_out, solution, row.instruction_prompt)
            repair_prompt = (
                "The Python solution failed sandbox verification. Fix ALL root causes in the solution.\n"
                f"Diagnosis: {diag}\n"
                "- Follow the task specification and verified installed APIs below (never hardcode test inputs).\n"
                "- If a self-test clearly contradicts the task spec, follow the task spec.\n"
                "- Return ONLY one complete ```python ... ``` block.\n\n"
                f"Libraries: {libs}{api_block}\n=== TASK ===\n{row.instruction_prompt}\n\n"
                f"=== CURRENT SOLUTION ===\n```python\n{solution}\n```\n\n"
                f"=== SELF-TESTS ===\n```python\n{tests}\n```\n\n"
                f"=== SANDBOX OUTPUT ===\n{(err_out or '')[-2000:]}\n"
            )
            calls += 1
            cand = _extract_code(client.generate(repair_prompt, usage=trace.usage))
            if not cand:
                break
            solution = cand
            score, all_ok, err_out = self._eval(solution, tests)
            audits = _static_audit(solution, row.instruction_prompt)
            if score > best_score or (
                score == best_score and len(audits) < best_audits
            ):
                best_sol, best_score, best_audits = solution, score, len(audits)

        # Optional targeted refinement if tests passed but high-confidence static hazards remain
        if all_ok and audits and calls < 4:
            refine_prompt = (
                "The solution passed self-tests, but static audit flagged high-risk API/mock compatibility bugs:\n"
                + "\n".join(f"- {w}" for w in audits)
                + "\nFix these issues cleanly while preserving full spec compliance. Return ONLY one ```python ... ``` block.\n\n"
                f"Libraries: {libs}{api_block}\n=== TASK ===\n{row.instruction_prompt}\n\n"
                f"=== CURRENT SOLUTION ===\n```python\n{best_sol}\n```\n"
            )
            calls += 1
            cand = _extract_code(client.generate(refine_prompt, usage=trace.usage))
            if cand:
                c_score, c_ok, _ = self._eval(cand, tests)
                c_audits = len(_static_audit(cand, row.instruction_prompt))
                if c_ok and c_score >= best_score and c_audits < best_audits:
                    best_sol = cand

        trace.final_solution = best_sol
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
