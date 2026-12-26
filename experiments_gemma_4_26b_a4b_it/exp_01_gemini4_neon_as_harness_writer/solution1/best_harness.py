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

_RUNNER = """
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
        _logs.append(f"FAIL {_name}: {_e}\\n" + "".join(_tb.format_exception(type(_e), _e, _e.__traceback__))[-500:])
    except Exception as _e:
        _crashes += 1
        _logs.append(f"CRASH {_name}: {type(_e).__name__}: {_e}\\n" + "".join(_tb.format_exception(type(_e), _e, _e.__traceback__))[-600:])
_sum = f"__RES__ passed={_passed} total={len(_tests)} crashes={_crashes} calls={_CALL_COUNT}"
if _crashes > 0 or _passed < len(_tests) or _CALL_COUNT == 0:
    if len(_tests) == 0 or _CALL_COUNT == 0:
        _logs.append("NO_TESTS_EXECUTED: self-tests did not invoke the target function.")
    sys.stderr.write("\\n".join(_logs) + "\\n" + _sum + "\\n")
    sys.exit(1)
print(_sum)
"""

_UTIL_MODS = {"os", "sys", "typing", "time", "math", "re", "json"}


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


def _probe_apis(instruction: str, libs: list[str]) -> str:
    mods: list[str] = []
    for a, b in re.findall(
        r"(?m)^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", instruction
    ):
        name = a or b
        if name and name.split(".")[0] not in _UTIL_MODS and name not in mods:
            mods.append(name)
    for lib in libs:
        if lib not in _UTIL_MODS and lib not in mods:
            mods.append(lib)
    if not mods[:5]:
        return ""
    probe = (
        "import importlib, inspect, sys\nlines = []\n"
        f"for name in {mods[:5]!r}:\n"
        "    try:\n"
        "        m = importlib.import_module(name)\n"
        "        pub = [a for a in dir(m) if not a.startswith('_')]\n"
        "        lines.append(f\"{name} ({getattr(m, '__version__', '')}): {pub[:28]}\")\n"
        "        shown = 0\n"
        "        for a in pub:\n"
        "            obj = getattr(m, a, None)\n"
        "            if inspect.isclass(obj) and getattr(obj, '__module__', '').startswith(name.split('.')[0]):\n"
        "                lines.append(f\"  class {name}.{a}: {[x for x in dir(obj) if not x.startswith('_')][:14]}\")\n"
        "                shown += 1\n"
        "                if shown >= 5: break\n"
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
            syms = [x for x in syms if x and x not in _UTIL_MODS]
            if syms and not any(x in used for x in syms):
                warns.append(
                    f"Starter import unused: `{s}` (verify the intended library/API is used)."
                )
    if not re.search(r"Exception:|error occurs|issue generating", instruction, re.I):
        for node in ast.walk(tree):
            if isinstance(node, ast.Try) and len(node.body) > 6:
                if any(
                    h.type is None
                    or (isinstance(h.type, ast.Name) and h.type.id == "Exception")
                    for h in node.handlers
                ):
                    warns.append(
                        "Broad `except Exception` wraps large core logic and may hide API bugs."
                    )
                    break
    return warns


class IntrospectVerifyAuditRepairHarness(AgenticHarness):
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

        # Call 1: Concise, API-grounded, spec-faithful solution
        sol_prompt = (
            "Write a complete, concise, self-contained Python solution for the task below.\n"
            "Guidelines:\n"
            "- Keep the exact starter imports, constants, function name, parameters, and defaults.\n"
            "- Use ONLY real APIs from the installed library docs below; actually use the imported libraries (if a high-level wrapper lacks support for an imported low-level library, use the imported library directly).\n"
            "- Keep I/O, HTTP, and subprocess calls clean and unit-test/mock friendly (avoid unnecessary wrappers or unrequested kwargs like extra open() args, and avoid broad `except Exception` hiding bugs unless required).\n"
            "- Raise ONLY exceptions specified by the prompt; do not add unrequested type/index rejections or fail on extra tuple fields/empty inputs. Never call plt.show(); use short timeouts on live network calls.\n"
            "- Match exact return types, tuple order, column names, date/string formatting, plot Axes/Figure objects, and randomness/seed behavior.\n"
            "- Return ONLY one ```python ... ``` block.\n\n"
            f"Libraries: {libs}{docs_block}\n=== TASK ===\n{row.instruction_prompt}\n"
        )
        calls += 1
        solution = _extract_code(client.generate(sol_prompt, usage=trace.usage))

        # Call 2: Blind, spec-driven executable self-tests
        sigs = "\n".join(re.findall(r"(?m)^(?:def|class)\s+\w+.*:$", solution)[:6])
        sig_note = f"\nAlready defined in scope:\n{sigs}\n" if sigs else ""
        test_prompt = (
            "Write 4 to 5 fast (<3s total), independent Python test functions named `def test_<case>():` using `assert` to strictly verify a solution to the task below.\n"
            "Rules:\n"
            "- Target function(s) and starter constants are ALREADY in global scope; do NOT redefine them.\n"
            "- Import needed test libs; use relative paths (current dir is an isolated temp dir); never call plt.show(); mock external network URLs.\n"
            "- Verify: (1) end-to-end happy path using realistic formats matching starter imports (e.g., .xls if xlwt is imported, round-trip file read/decryption checking real content); "
            "(2) exact return types, tuple order/types, DataFrame columns/dtypes/values, Axes/Figure types; "
            "(3) edge cases (empty/boundary inputs, custom args, plain RangeIndex DataFrames unless DatetimeIndex is required, extra tuple items if applicable, seed reproducibility, non-monotonic/random behavior if synthetic data is generated); "
            "(4) every required exception AND confirming valid inputs do not raise unexpected errors.\n"
            "- Do NOT invoke tests at top level. Return ONLY one ```python ... ``` block.\n\n"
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

        # If tests failed to compile or never invoked the target while solution loaded cleanly, regenerate tests once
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

        # Calls 3-4: On-demand live API probe + targeted repair (switching to clean alternative on second failure)
        while not all_ok and calls < 4:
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
            strategy = (
                "Diagnose the sandbox failure below and fix ALL root causes in the solution."
                if calls == 2
                else "Previous repair still failed. Step back and rewrite a cleaner alternative implementation using the verified installed APIs directly rather than repeating the same failing approach."
            )
            repair_prompt = (
                f"{strategy}\n"
                "- Strictly follow the task specification and verified installed APIs below (never hardcode test inputs).\n"
                "- If a self-test assertion clearly contradicts the task spec, follow the task spec.\n"
                "- Return ONLY one complete ```python ... ``` block.\n\n"
                f"Libraries: {libs}{docs_block}{probe_block}{audit_block}\n=== TASK ===\n{row.instruction_prompt}\n\n"
                f"=== CURRENT SOLUTION ===\n```python\n{solution}\n```\n\n"
                f"=== SELF-TESTS ===\n```python\n{tests}\n```\n\n"
                f"=== SANDBOX OUTPUT ===\n{err_out[-1800:]}\n"
            )
            calls += 1
            cand = _extract_code(client.generate(repair_prompt, usage=trace.usage))
            if not cand:
                continue
            solution = cand
            score, all_ok, err_out = self._eval(solution, tests)
            audits = _static_audit(solution, row.instruction_prompt)
            if score > best_score or (
                score == best_score and len(audits) < best_audits
            ):
                best_sol, best_score, best_audits = solution, score, len(audits)

        # If tests passed but high-confidence static hazards remain (e.g. unused starter lib or plt.show), refine safely
        if all_ok and audits and calls < 4:
            probe = _probe_apis(row.instruction_prompt, libs)
            probe_block = (
                f"\n=== LIVE INSTALLED API PROBE ===\n{probe}\n" if probe else ""
            )
            refine_prompt = (
                "The solution passed self-tests, but static audit flagged potential spec/API issues:\n"
                + "\n".join(f"- {w}" for w in audits)
                + "\nFix any genuine issues cleanly using the verified installed APIs while preserving full spec compliance.\n"
                "Return ONLY one complete ```python ... ``` block.\n\n"
                f"Libraries: {libs}{docs_block}{probe_block}\n=== TASK ===\n{row.instruction_prompt}\n\n"
                f"=== CURRENT SOLUTION ===\n```python\n{best_sol}\n```\n"
            )
            calls += 1
            cand = _extract_code(client.generate(refine_prompt, usage=trace.usage))
            if cand:
                c_score, c_ok, _ = self._eval(cand, tests)
                c_audits = len(_static_audit(cand, row.instruction_prompt))
                if c_ok and c_score >= best_score and c_audits < best_audits:
                    best_sol = cand

        trace.final_solution = best_sol or solution
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
