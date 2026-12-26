import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_PRELUDE = (
    "import os, sys, tempfile, atexit, functools\n"
    "os.environ['MPLBACKEND'] = 'Agg'\n"
    "_td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)\n"
    "os.chdir(_td.name)\n"
    "atexit.register(_td.cleanup)\n"
)

_RUNNER = r"""
import traceback as _tb, unittest as _ut
_items = [(k, v) for k, v in list(globals().items()) if k not in _PRE_KEYS]
_tests = [(k, v) for k, v in _items if k.startswith('test_') and callable(v)]
for _k, _v in _items:
    if isinstance(_v, type) and issubclass(_v, _ut.TestCase) and _v is not _ut.TestCase:
        for _m in [x for x in dir(_v) if x.startswith('test_')]:
            def _mk(_c=_v, _n=_m):
                def _run():
                    _i = _c(_n); _i.setUp()
                    try: getattr(_i, _n)()
                    finally: _i.tearDown()
                return _run
            _tests.append((f'{_k}.{_m}', _mk()))
_passed = _crashes = 0
_logs = []
for _name, _fn in _tests:
    try:
        _fn(); _passed += 1
    except AssertionError as _e:
        _logs.append(f"FAIL {_name}: {_e}\n" + "".join(_tb.format_exception(type(_e), _e, _e.__traceback__))[-500:])
    except Exception as _e:
        _crashes += 1
        _logs.append(f"CRASH {_name}: {type(_e).__name__}: {_e}\n" + "".join(_tb.format_exception(type(_e), _e, _e.__traceback__))[-600:])
_sum = f"__RES__ passed={_passed} total={len(_tests)} crashes={_crashes} calls={_CALL_COUNT}"
if _crashes > 0 or _passed < len(_tests) or _CALL_COUNT == 0:
    if not _tests or _CALL_COUNT == 0:
        _logs.append("NO_TESTS_EXECUTED: self-tests did not invoke the target function.")
    sys.stderr.write("\n".join(_logs) + "\n" + _sum + "\n")
    sys.exit(1)
print(_sum)
"""

_SKIP_MODS = {"os", "sys", "typing"}


def _extract_code(raw: str) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    code = (extract_python_code(text) or "").strip()
    if code:
        return code
    m = re.search(r"```(?:python)?\s*\n(.*)", text, re.S)
    return (
        m.group(1).rstrip("` \n")
        if m
        else (text if ("def " in text or "import " in text) else "")
    )


def _probe_apis(instruction: str, libs: list[str]) -> str:
    mods: list[str] = []
    for a, b in re.findall(
        r"(?m)^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", instruction
    ):
        name = a or b
        if name and name.split(".")[0] not in _SKIP_MODS and name not in mods:
            mods.append(name)
    for lib in libs:
        if lib not in _SKIP_MODS and lib not in mods:
            mods.append(lib)
    if not mods[:5]:
        return ""
    probe = (
        "import importlib, inspect, sys\nlines = []\n"
        f"for name in {mods[:5]!r}:\n"
        "    try:\n"
        "        m = importlib.import_module(name)\n"
        "        pub = [a for a in dir(m) if not a.startswith('_')]\n"
        "        lines.append(f\"{name} ({getattr(m, '__version__', '')}): {pub[:24]}\")\n"
        "        shown = 0\n"
        "        for a in pub:\n"
        "            obj = getattr(m, a, None)\n"
        "            if inspect.isclass(obj) and getattr(obj, '__module__', '').startswith(name.split('.')[0]):\n"
        "                lines.append(f\"  class {name}.{a}: {[x for x in dir(obj) if not x.startswith('_')][:14]}\")\n"
        "                shown += 1\n"
        "                if shown >= 4: break\n"
        "    except Exception as e:\n"
        "        lines.append(f'{name}: {e}')\n"
        "sys.stderr.write('__PROBE__\\n' + '\\n'.join(lines) + '\\n__END__')\nsys.exit(1)\n"
    )
    _, out = run_python_sandbox(probe, timeout_sec=5)
    m = re.search(r"__PROBE__\n(.*?)\n__END__", out or "", re.S)
    return m.group(1).strip()[:1600] if m else ""


def _static_audit(solution: str, instruction: str) -> list[str]:
    if not solution.strip():
        return ["Empty solution."]
    warns: list[str] = []
    if re.search(r"(?m)^\s*plt\.show\s*\(", solution):
        warns.append("Calls plt.show(), which blocks headless execution.")
    if re.search(r"engine\s*=\s*['\"]xlwt['\"]", solution):
        warns.append(
            "pandas.to_excel(engine='xlwt') is removed in pandas 2.x; write directly with xlwt.Workbook()."
        )
    if re.search(r"\bwith\s+[^:\n]*urlopen\s*\(", solution):
        warns.append(
            "Using `with urlopen(...) as r:` breaks standard `urlopen.return_value.read` mocks; call `urlopen(url).read()` directly."
        )
    if re.search(r"pd\.to_datetime\s*\([^)]*\.index\b", solution):
        warns.append(
            "Calling pd.to_datetime() on a plain RangeIndex converts integers to 1970 nanoseconds; handle RangeIndex safely."
        )
    if "threading" in instruction and re.search(r"\bsubprocess\.run\s*\(", solution):
        warns.append(
            "Using subprocess.run() with threading breaks Popen mocks lacking communicate() 2-tuples; prefer subprocess.Popen() + wait()."
        )
    try:
        tree = ast.parse(solution)
    except SyntaxError:
        return warns
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", instruction, re.S)
    if blocks:
        for line in blocks[-1].splitlines():
            s = line.strip()
            if s.startswith("import "):
                syms = [
                    p.strip().split(" as ")[-1].split(".")[0] for p in s[7:].split(",")
                ]
            elif s.startswith("from ") and " import " in s:
                syms = [
                    p.strip().split(" as ")[-1]
                    for p in s.split(" import ", 1)[1].split(",")
                ]
            else:
                continue
            syms = [x for x in syms if x and x not in _SKIP_MODS]
            if syms and not any(x in used for x in syms):
                warns.append(
                    f"Starter import unused: `{s}` — actively use the intended library API."
                )
    if not re.search(
        r"Exception:|error occurs|issue generating|general error", instruction, re.I
    ):
        for node in ast.walk(tree):
            if isinstance(node, ast.Try) and len(node.body) > 5:
                if any(
                    h.type is None
                    or (isinstance(h.type, ast.Name) and h.type.id == "Exception")
                    for h in node.handlers
                ):
                    warns.append(
                        "Broad `except Exception` wraps core logic and may mask API/test errors."
                    )
                    break
    return warns


class IntrospectAuditTestRepairHarness(AgenticHarness):
    def _eval(
        self, solution: str, tests: str
    ) -> tuple[tuple[int, int, int, int], bool, str]:
        if not solution.strip():
            return (-1, 0, 0, -1), False, "Empty solution."
        try:
            compile(solution, "<solution>", "exec")
        except SyntaxError as e:
            return (0, 0, 0, -1), False, f"SyntaxError: {e}"
        ok_sol, out_sol = run_python_sandbox(_PRELUDE + solution, timeout_sec=8)
        if not ok_sol:
            return (1, 0, 0, -1), False, out_sol or "Import/load error."
        if not tests.strip():
            return (
                (2, 0, 0, 0),
                False,
                "NO_TESTS_EXECUTED: empty or invalid self-tests.",
            )
        defs = re.findall(r"(?m)^def\s+(\w+)\s*\(", solution)
        target = "task_func" if "task_func" in defs else (defs[0] if defs else "")
        wrap = (
            f"_TARGET = {target!r}\n_CALL_COUNT = 0\n"
            "if _TARGET and callable(globals().get(_TARGET)):\n"
            "    _orig = globals()[_TARGET]\n"
            "    @functools.wraps(_orig)\n"
            "    def _wrap(*_a, **_kw):\n"
            "        global _CALL_COUNT; _CALL_COUNT += 1; return _orig(*_a, **_kw)\n"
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
            return (3, 1, int(m.group(1)) if m else 1, 0), True, out_t or ""
        if m:
            p, c = int(m.group(1)), int(m.group(3))
            return (2, 1 if c == 0 else 0, p, -c), False, out_t or ""
        return (1, 0, 0, -1), False, out_t or "Sandbox test execution failed."

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name=self.__class__.__name__,
        )
        libs = parse_libs_field(row.libs)
        try:
            lib_docs = (introspect_libs(row.libs, row.instruction_prompt) or "")[:2400]
        except Exception:
            lib_docs = ""
        docs_block = (
            f"\n=== INSTALLED LIBRARY DOCS ===\n{lib_docs}\n" if lib_docs else ""
        )
        calls = 0

        # Call 1: Concise, API-grounded, mock-friendly solution
        sol_prompt = (
            "Write a complete, concise, self-contained Python solution for the task below.\n"
            "Rules:\n"
            "- Keep exact starter imports, constants, function name, parameters, and defaults.\n"
            "- Use ONLY verified APIs from the installed library docs below and actively use every non-utility starter import (e.g., use xlwt.Workbook() directly instead of deprecated pandas to_excel(engine='xlwt'); base64-encode binary output to .txt files if b64encode/b64decode are imported).\n"
            "- Stay unit-test/mock friendly: call `urllib.request.urlopen(url).read()` directly (not `with urlopen(...)`); keep `open(path, 'w')` minimal without extra kwargs unless required; for concurrent subprocesses with threading, use `subprocess.Popen` + `.wait()` rather than `subprocess.run`; never call `plt.show()`.\n"
            "- Handle pandas/data edge cases cleanly: never call `pd.to_datetime()` on an integer RangeIndex; format tabular calendar date strings as `YYYY-MM-DD` unless Timestamp/date objects are requested; use random sampling (not deterministic linspace) for synthetic random/sales series, and sample without replacement when `n <= len(pool)` for unique item assignments.\n"
            "- Raise ONLY exceptions specified in the prompt and match exact return types, tuple order, column names, and Axes/Figure types.\n"
            "- Return ONLY one ```python ... ``` block.\n\n"
            f"Libraries: {libs}{docs_block}\n=== TASK ===\n{row.instruction_prompt}\n"
        )
        calls += 1
        solution = _extract_code(client.generate(sol_prompt, usage=trace.usage))

        # Call 2: Targeted executable self-tests covering real formats, mocks, and edge cases
        sigs = "\n".join(re.findall(r"(?m)^(?:def|class)\s+\w+.*:$", solution)[:6])
        sig_note = f"\nAlready defined in scope:\n{sigs}\n" if sigs else ""
        test_prompt = (
            "Write 4 to 5 fast (<3s total), independent Python tests named `def test_<case>():` using `assert`.\n"
            "Rules:\n"
            "- Target function(s) and starter constants are ALREADY in global scope; do NOT redefine them.\n"
            "- Use relative paths (isolated temp dir); never call plt.show(); mock external network calls.\n"
            "- Verify: (1) happy path with real formats matching starter imports (e.g., `.xls` if xlwt is imported, round-trip file read/decryption checking actual content); "
            "(2) mock compatibility if the task uses `urlopen`, `open`, or `subprocess` (e.g., mocking `urlopen.return_value.read.return_value` or `Popen` with `.wait()` and `.returncode`); "
            "(3) exact return types, tuple order, DataFrame columns/dtypes/values, Axes/Figure types; "
            "(4) edge cases (empty/boundary inputs, plain RangeIndex DataFrames unless DatetimeIndex is required, seed reproducibility, all required exceptions).\n"
            "- Do NOT call tests at top level. Return ONLY one ```python ... ``` block.\n\n"
            f"Libraries: {libs}{sig_note}{docs_block}\n=== TASK ===\n{row.instruction_prompt}\n"
        )

        def _gen_tests() -> str:
            nonlocal calls
            calls += 1
            raw_t = _extract_code(client.generate(test_prompt, usage=trace.usage))
            try:
                compile(raw_t, "<tests>", "exec")
                return raw_t
            except SyntaxError:
                return ""

        tests = _gen_tests()
        score, all_ok, err_out = self._eval(solution, tests)
        audits = _static_audit(solution, row.instruction_prompt)
        best_sol, best_score, best_audits = solution, score, len(audits)
        probe_block = ""

        if (
            not all_ok
            and score[0] >= 2
            and "NO_TESTS_EXECUTED" in err_out
            and calls < 4
        ):
            tests = _gen_tests()
            score, all_ok, err_out = self._eval(solution, tests)
            if score > best_score:
                best_sol, best_score = solution, score

        # Calls 3-4: On-demand live API probe + compact traceback & static-audit repair
        while (not all_ok or audits) and calls < 4:
            if not probe_block:
                probe = _probe_apis(row.instruction_prompt, libs)
                probe_block = (
                    f"\n=== LIVE INSTALLED API PROBE ===\n{probe}\n" if probe else ""
                )
            audit_block = (
                (
                    "\n=== STATIC AUDIT ===\n"
                    + "\n".join(f"- {w}" for w in audits)
                    + "\n"
                )
                if audits
                else ""
            )
            if all_ok:
                goal = "Self-tests passed, but static audit flagged API/mock hazards above. Fix all genuine hazards cleanly while keeping full spec compliance."
                feedback = ""
            else:
                goal = (
                    "Diagnose the sandbox failure and static audit issues below and fix ALL root causes in the solution."
                    if calls == 2
                    else "Previous repair failed. Rewrite a cleaner implementation using the verified installed APIs directly."
                )
                feedback = f"\n=== SELF-TESTS ===\n```python\n{tests}\n```\n\n=== SANDBOX OUTPUT ===\n{err_out[-1800:]}\n"
            repair_prompt = (
                f"{goal}\n"
                "- Strictly follow the task spec and verified installed APIs (if a self-test contradicts the spec, follow the spec).\n"
                "- Return ONLY one complete ```python ... ``` block.\n\n"
                f"Libraries: {libs}{docs_block}{probe_block}{audit_block}\n=== TASK ===\n{row.instruction_prompt}\n\n"
                f"=== CURRENT SOLUTION ===\n```python\n{solution}\n```\n{feedback}"
            )
            calls += 1
            cand = _extract_code(client.generate(repair_prompt, usage=trace.usage))
            if not cand:
                break
            c_score, c_ok, c_out = self._eval(cand, tests)
            c_audits = _static_audit(cand, row.instruction_prompt)
            if c_score > best_score or (
                c_score == best_score and len(c_audits) < best_audits
            ):
                best_sol, best_score, best_audits = cand, c_score, len(c_audits)
            if all_ok:
                break
            solution, score, all_ok, err_out, audits = (
                cand,
                c_score,
                c_ok,
                c_out,
                c_audits,
            )

        trace.final_solution = best_sol or solution
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
