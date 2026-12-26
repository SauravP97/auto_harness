import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_PRELUDE = (
    "import os, tempfile, atexit\n"
    "os.environ['MPLBACKEND'] = 'Agg'\n"
    "_td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)\n"
    "os.chdir(_td.name)\n"
    "atexit.register(_td.cleanup)\n"
)

_RUNNER = """
import traceback as _tb
_fns = [v for k, v in list(globals().items()) if k.startswith('test_') and callable(v) and k not in _PRE_KEYS]
if _fns:
    _passed = _crashes = 0
    for _fn in _fns:
        try:
            _fn()
            _passed += 1
        except AssertionError as _e:
            print(f"FAIL {_fn.__name__}: {_e}")
            print("".join(_tb.format_exception(type(_e), _e, _e.__traceback__))[-600:])
        except Exception as _e:
            _crashes += 1
            print(f"CRASH {_fn.__name__}: {type(_e).__name__}: {_e}")
            print("".join(_tb.format_exception(type(_e), _e, _e.__traceback__))[-700:])
    print(f"__RES__ passed={_passed} total={len(_fns)} crashes={_crashes}")
"""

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
        "import importlib, inspect\n"
        f"for name in {targets!r}:\n"
        "    try:\n"
        "        m = importlib.import_module(name)\n"
        "        ver = getattr(m, '__version__', '')\n"
        "        pub = [a for a in dir(m) if not a.startswith('_')]\n"
        "        print(f'{name} ({ver}): {pub[:30]}')\n"
        "        shown = 0\n"
        "        for a in pub:\n"
        "            obj = getattr(m, a, None)\n"
        "            if inspect.isclass(obj) and getattr(obj, '__module__', '').startswith(name.split('.')[0]):\n"
        "                meths = [x for x in dir(obj) if not x.startswith('_')][:15]\n"
        "                print(f'  class {name}.{a}: {meths}')\n"
        "                shown += 1\n"
        "                if shown >= 5: break\n"
        "    except Exception as e:\n"
        "        print(f'{name}: {e}')\n"
    )
    ok, out = run_python_sandbox(probe, timeout_sec=5)
    return out.strip()[:1800] if ok and out.strip() else ""


class IntrospectVerifyRepairHarness(AgenticHarness):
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
        script = (
            f"{_PRELUDE}\n{solution}\n_PRE_KEYS = set(globals())\n{tests}\n{_RUNNER}"
        )
        ok_t, out_t = run_python_sandbox(script, timeout_sec=10)
        m = re.search(r"__RES__ passed=(\d+) total=(\d+) crashes=(\d+)", out_t)
        if m:
            passed, total, crashes = int(m.group(1)), int(m.group(2)), int(m.group(3))
            all_ok = total > 0 and crashes == 0 and passed == total
            return (2, 1 if crashes == 0 else 0, passed, -crashes), all_ok, out_t
        if ok_t:
            return (2, 1, 1, 0), True, out_t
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
            lib_docs = (introspect_libs(row.libs, row.instruction_prompt) or "")[:3600]
        except Exception:
            lib_docs = ""
        docs_block = (
            f"\n=== INSTALLED LIBRARY API DOCS ===\n{lib_docs}\n" if lib_docs else ""
        )
        calls = 0

        # Call 1: API-grounded, mock-friendly, spec-faithful solution
        sol_prompt = (
            "Write a complete, concise, self-contained Python solution for the task below.\n"
            "Rules:\n"
            "- Keep the exact starter imports, constants, function name, parameters, and defaults.\n"
            "- Use ONLY real signatures/methods from the installed library docs below. If a high-level wrapper lacks support for an imported low-level library (e.g., pandas missing an Excel writer engine), use the imported library directly.\n"
            "- Keep I/O, HTTP, and subprocess calls simple and unit-test/mock friendly: avoid unnecessary wrappers or unrequested kwargs (e.g., direct urllib.request.urlopen(url).read(), open(path, 'w'), response.text for HTML, and subprocess.Popen reading .returncode/.poll() rather than returning wait()'s value).\n"
            "- Validate ONLY the error conditions explicitly required by the prompt; do NOT reject valid duck-typed inputs or wrap core library calls in a broad `except Exception` that hides AttributeError/TypeError bugs.\n"
            "- Match exact return types, tuple ordering, DataFrame columns/formatting (e.g., date strings vs objects), plot Axes/Figure objects, and seed behavior. Never call plt.show(); use short timeouts on live network calls.\n"
            "- Keep code concise (no lengthy docstrings). Return ONLY one ```python ... ``` block.\n\n"
            f"Libraries: {libs}{docs_block}\n=== TASK ===\n{row.instruction_prompt}\n"
        )
        calls += 1
        solution = _extract_code(client.generate(sol_prompt, usage=trace.usage))

        # Call 2: Spec-driven isolated self-tests (without seeing solution body)
        sigs = "\n".join(re.findall(r"(?m)^(?:def|class)\s+\w+.*:$", solution)[:8])
        sig_note = f"\nDefinitions already in scope:\n{sigs}\n" if sigs else ""
        test_prompt = (
            "Write 4 to 5 fast (<3s total), independent Python test functions named `def test_<case>():` using `assert` to strictly verify a solution to the task below.\n"
            "Rules:\n"
            "- Assume target function(s) and starter constants are ALREADY in global scope; do NOT redefine them.\n"
            "- Import needed test libraries; use relative file paths (current dir is an isolated temp dir); never call plt.show(); mock network URLs with unittest.mock instead of making live HTTP calls.\n"
            "- Test: (1) end-to-end happy path with realistic inputs matching imported libraries (e.g., .xls filenames if xlwt is imported, round-trip read/decryption if files/crypto are used, default args); "
            "(2) exact return types, tuple element types/order, DataFrame columns/dtypes/formats, Axes/Figure types; "
            "(3) edge cases (empty/boundary inputs, custom args, seed determinism if applicable); "
            "(4) every exception required by the prompt AND confirming valid inputs do not raise errors.\n"
            "- Do NOT invoke test functions at top level. Return ONLY one ```python ... ``` block.\n\n"
            f"Libraries: {libs}{sig_note}{docs_block}\n=== TASK ===\n{row.instruction_prompt}\n"
        )
        calls += 1
        tests = _extract_code(client.generate(test_prompt, usage=trace.usage))
        try:
            compile(tests, "<tests>", "exec")
        except SyntaxError:
            tests = ""

        score, all_ok, err_out = self._eval(solution, tests)
        best_sol, best_score = solution, score
        probe_block = ""

        # Calls 3-4: Compact traceback + live installed-API diagnostic repair
        while not all_ok and calls < 4:
            if not probe_block:
                probe = _probe_installed_apis(row.instruction_prompt, libs)
                probe_block = (
                    f"\n=== LIVE INSTALLED API PROBE ===\n{probe}\n" if probe else ""
                )
            repair_prompt = (
                "The Python solution failed sandbox verification. Diagnose the traceback and fix all root causes in the solution.\n"
                "- Strictly follow the task specification and verified installed APIs below (do NOT hardcode test inputs).\n"
                "- If a self-test assertion clearly contradicts the task spec, follow the task spec.\n"
                "- Keep code concise and return ONLY one complete ```python ... ``` block.\n\n"
                f"Libraries: {libs}{docs_block}{probe_block}\n=== TASK ===\n{row.instruction_prompt}\n\n"
                f"=== CURRENT SOLUTION ===\n```python\n{solution}\n```\n\n"
                f"=== SELF-TESTS ===\n```python\n{tests}\n```\n\n"
                f"=== SANDBOX TRACEBACK ===\n{err_out[-2000:]}\n"
            )
            calls += 1
            cand = _extract_code(client.generate(repair_prompt, usage=trace.usage))
            if not cand:
                break
            solution = cand
            score, all_ok, err_out = self._eval(solution, tests)
            if score > best_score:
                best_sol, best_score = solution, score

        trace.final_solution = best_sol
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
