import ast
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
    "_tmp_dir = tempfile.TemporaryDirectory()\n"
    "os.chdir(_tmp_dir.name)\n"
    "atexit.register(_tmp_dir.cleanup)\n"
)

_RUNNER = """
import traceback as _tb
_tests = [v for k, v in list(globals().items()) if k.startswith('test_') and callable(v) and k not in _PRE_KEYS]
if _tests:
    _passed = _crashes = 0
    for _fn in _tests:
        try:
            _fn()
            _passed += 1
            print(f"__PASS__ {_fn.__name__}")
        except AssertionError as _e:
            print(f"__ASSERT__ {_fn.__name__}: {_e}")
        except Exception as _e:
            _crashes += 1
            print(f"__CRASH__ {_fn.__name__}: {type(_e).__name__}: {_e}")
            print("".join(_tb.format_exception(type(_e), _e, _e.__traceback__))[-700:])
    print(f"__SUMMARY__ passed={_passed} total={len(_tests)} crashes={_crashes}")
"""

_BASIC_STDLIB = {"os", "sys", "math", "re", "json", "typing", "random", "datetime"}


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
    return text if "def " in text else ""


def _gather_api_docs(row: DataSetRow, libs: list[str]) -> str:
    if not libs:
        return ""
    ordered = [l for l in libs if l not in _BASIC_STDLIB] + [
        l for l in libs if l in _BASIC_STDLIB
    ]
    budget = max(700, 3600 // max(1, len(ordered)))
    parts: list[str] = []
    for lib in ordered:
        try:
            doc = (introspect_libs(str([lib]), row.instruction_prompt) or "").strip()
            if doc:
                parts.append(doc[:budget])
        except Exception:
            continue
    if parts:
        return "\n".join(parts)[:4000]
    try:
        return (introspect_libs(row.libs, row.instruction_prompt) or "")[:3600]
    except Exception:
        return ""


def _probe_runtime_apis(libs: list[str], err_text: str) -> str:
    targets = [l for l in libs if l not in _BASIC_STDLIB][:4] or libs[:3]
    if not targets:
        return ""
    probe = (
        "import importlib, inspect\n"
        f"for name in {targets!r}:\n"
        "    try:\n"
        "        m = importlib.import_module(name)\n"
        "        ver = getattr(m, '__version__', '')\n"
        "        attrs = [a for a in dir(m) if not a.startswith('_')][:35]\n"
        "        print(f'{name} ({ver}): {attrs}')\n"
        "        for a in attrs:\n"
        "            obj = getattr(m, a, None)\n"
        "            if inspect.isclass(obj) and getattr(obj, '__module__', '').startswith(name):\n"
        "                meths = [x for x in dir(obj) if not x.startswith('_')][:20]\n"
        "                print(f'  class {name}.{a}: {meths}')\n"
        "    except Exception as e:\n"
        "        print(f'{name}: import err {e}')\n"
    )
    ok, out = run_python_sandbox(probe, timeout_sec=5)
    return out.strip()[:1400] if ok and out.strip() else ""


def _audit_solution(solution: str, instruction: str) -> list[str]:
    warnings: list[str] = []
    if not solution.strip():
        return ["Empty solution."]
    if re.search(r"(?m)^\s*plt\.show\s*\(", solution):
        warnings.append("Calls plt.show(), which blocks headless execution.")
    if re.search(r"engine\s*=\s*['\"]xlwt['\"]", solution):
        warnings.append(
            "Uses deprecated pandas engine='xlwt'; use xlwt.Workbook() directly."
        )
    if "urllib.request" in instruction and "urllib.request.Request(" in solution:
        warnings.append(
            "Wraps URL in urllib.request.Request(...); prefer direct urllib.request.urlopen(url) for mock compatibility."
        )
    try:
        tree = ast.parse(solution)
    except SyntaxError:
        return warnings
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name) and node.type.id == "Exception"
            )
            if is_broad and any(
                isinstance(p, ast.Try) and len(p.body) > 6
                for p in ast.walk(tree)
                if node in getattr(p, "handlers", [])
            ):
                warnings.append(
                    "Broad `except Exception` wraps large core logic and may mask API/AttributeError bugs."
                )
                break
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", instruction, re.S)
    if blocks:
        starter = blocks[-1]
        used_names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        for line in starter.splitlines():
            line = line.strip()
            if line.startswith("import "):
                syms = [
                    p.strip().split(" as ")[-1].split(".")[0]
                    for p in line[7:].split(",")
                ]
            elif line.startswith("from ") and " import " in line:
                syms = [
                    p.strip().split(" as ")[-1]
                    for p in line.split(" import ", 1)[1].split(",")
                ]
            else:
                continue
            syms = [s for s in syms if s and s not in _BASIC_STDLIB]
            if syms and not any(s in used_names for s in syms):
                warnings.append(
                    f"Starter import unused in solution: `{line}` (verify you are using the intended library)."
                )
    return warnings


class IntrospectAuditRepairHarness(AgenticHarness):
    def _eval_candidate(
        self, solution: str, tests: str
    ) -> tuple[tuple[int, int, int, int], bool, str]:
        if not solution.strip():
            return (0, 0, 0, -1), False, "Empty solution."
        try:
            compile(solution, "<solution>", "exec")
        except SyntaxError as e:
            return (0, 0, 0, -1), False, f"SyntaxError: {e}"
        ok_sol, out_sol = run_python_sandbox(_PRELUDE + solution, timeout_sec=8)
        if not ok_sol:
            return (0, 0, 0, -1), False, out_sol
        if not tests.strip():
            return (1, 1, 0, 0), False, "No runnable self-tests."
        script = (
            f"{_PRELUDE}\n{solution}\n_PRE_KEYS = set(globals())\n{tests}\n{_RUNNER}"
        )
        ok_t, out_t = run_python_sandbox(script, timeout_sec=10)
        m = re.search(r"__SUMMARY__ passed=(\d+) total=(\d+) crashes=(\d+)", out_t)
        if m:
            passed, total, crashes = int(m.group(1)), int(m.group(2)), int(m.group(3))
            no_crash = 1 if crashes == 0 else 0
            all_ok = crashes == 0 and total > 0 and passed == total
            return (1, no_crash, passed, -crashes), all_ok, out_t
        if ok_t:
            return (1, 1, 1, 0), True, out_t
        is_assert = "AssertionError" in out_t and not any(
            k in out_t for k in ("AttributeError", "TypeError", "NameError", "Timeout")
        )
        return (1, 1 if is_assert else 0, 0, 0 if is_assert else -1), False, out_t

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name=self.__class__.__name__,
        )
        libs = parse_libs_field(row.libs)
        api_docs = _gather_api_docs(row, libs)
        docs_block = (
            f"\n=== INSTALLED LIBRARY API REFERENCE ===\n{api_docs}\n"
            if api_docs
            else ""
        )
        calls = 0

        # Call 1: API-grounded, mock-friendly, spec-faithful solution generation
        sol_prompt = (
            "Write a complete, concise, self-contained Python solution for the task below.\n"
            "Requirements:\n"
            "- Keep the exact starter imports, constants, function name, parameters, and defaults.\n"
            "- Use ONLY real signatures/methods from the installed libraries below. If a high-level wrapper lacks support for an imported low-level library (e.g., pandas missing an Excel engine), use the imported library directly.\n"
            "- Use starter imports idiomatically and keep I/O/subprocess calls mock-friendly (avoid unnecessary wrappers or extra kwargs not requested; e.g., prefer direct urlopen(url).read(), simple open(path, 'w'), and Popen with .returncode/.poll() when concurrency is needed).\n"
            "- Validate inputs explicitly before core logic; NEVER wrap core library calls in a broad `except Exception` that hides AttributeError/TypeError bugs.\n"
            "- Match exact return types, tuple ordering, DataFrame columns/value formats (e.g., date strings vs objects), plot Axes/Figure objects, and required exceptions. Never call plt.show().\n"
            "- Avoid verbose docstrings. Return ONLY one ```python ... ``` block.\n\n"
            f"Libraries: {libs}{docs_block}\n=== TASK ===\n{row.instruction_prompt}\n"
        )
        calls += 1
        solution = _extract_code(client.generate(sol_prompt, usage=trace.usage))

        # Call 2: Modular spec-driven self-test suite (without seeing solution body)
        sigs = "\n".join(re.findall(r"(?m)^(?:def|class)\s+\w+.*:$", solution)[:8])
        sig_note = f"\nDefinitions already in scope:\n{sigs}\n" if sigs else ""
        test_prompt = (
            "Write 4 to 6 concise, fast (<3s total) independent test functions named `def test_<case>():` using `assert` to strictly verify a solution to the task below.\n"
            "Rules:\n"
            "- Assume the target function(s) and starter constants are ALREADY defined in global scope; do NOT redefine them.\n"
            "- Import any libraries needed by tests; use relative paths in current temp dir (already isolated); never call plt.show() or make live network calls (mock URLs if needed).\n"
            "- Cover: (1) happy-path end-to-end call verifying exact return types, tuple lengths, DataFrame columns/types, Axes/Figure types, and round-trip file read/decryption with realistic extensions (e.g. .xls, .csv, .txt); "
            "(2) edge cases (empty/single inputs, custom params, seed determinism if applicable); "
            "(3) every required exception case AND confirming valid inputs do not raise unexpected errors.\n"
            "- Do not call test functions at top level (a runner invokes every `test_*`). Return ONLY one ```python ... ``` block.\n\n"
            f"Libraries: {libs}{sig_note}{docs_block}\n=== TASK ===\n{row.instruction_prompt}\n"
        )
        calls += 1
        tests = _extract_code(client.generate(test_prompt, usage=trace.usage))
        try:
            compile(tests, "<tests>", "exec")
        except SyntaxError:
            tests = ""

        score, all_ok, err_out = self._eval_candidate(solution, tests)
        audits = _audit_solution(solution, row.instruction_prompt)
        best_sol, best_score, best_audits = solution, score, len(audits)
        if not all_ok:
            trace.errors.append(f"call1_eval: {err_out[-500:]}")

        # Calls 3-4: Dynamic-probe diagnostic repair loop (if failed) OR targeted audit refinement (if warnings)
        while not all_ok and calls < 4:
            probe_info = _probe_runtime_apis(libs, err_out) if calls == 2 else ""
            probe_block = (
                f"\n=== LIVE INSTALLED API PROBE ===\n{probe_info}\n"
                if probe_info
                else ""
            )
            audit_block = (
                f"\n=== STATIC AUDIT WARNINGS ===\n"
                + "\n".join(f"- {w}" for w in audits)
                + "\n"
                if audits
                else ""
            )
            mode = (
                "Diagnose the sandbox failures below and fix all root causes in the solution."
                if calls == 2
                else "Previous repair still failed. Step back and write a clean, robust alternative implementation that fixes every remaining failure and strictly follows the installed APIs and task spec."
            )
            repair_prompt = (
                f"{mode}\n"
                "Do NOT hardcode test inputs. Keep code concise and return ONLY one complete ```python ... ``` block.\n\n"
                f"Libraries: {libs}{docs_block}{probe_block}{audit_block}\n=== TASK ===\n{row.instruction_prompt}\n\n"
                f"=== CURRENT SOLUTION ===\n```python\n{solution}\n```\n\n"
                f"=== SELF-TESTS ===\n```python\n{tests}\n```\n\n"
                f"=== SANDBOX OUTPUT ===\n{err_out[-2000:]}\n"
            )
            calls += 1
            cand = _extract_code(client.generate(repair_prompt, usage=trace.usage))
            if not cand:
                break
            solution = cand
            score, all_ok, err_out = self._eval_candidate(solution, tests)
            audits = _audit_solution(solution, row.instruction_prompt)
            if not all_ok:
                trace.errors.append(f"call{calls}_eval: {err_out[-400:]}")
            if score > best_score or (
                score == best_score and len(audits) < best_audits
            ):
                best_sol, best_score, best_audits = solution, score, len(audits)

        if all_ok and audits and calls < 4:
            refine_prompt = (
                "The solution passed self-tests, but static auditing flagged potential spec/API/mock-compatibility issues:\n"
                + "\n".join(f"- {w}" for w in audits)
                + "\nReview the task specification carefully and fix any genuine issues above while keeping the solution clean, fast, and spec-faithful.\n"
                "Return ONLY one complete ```python ... ``` block.\n\n"
                f"Libraries: {libs}{docs_block}\n=== TASK ===\n{row.instruction_prompt}\n\n"
                f"=== CURRENT SOLUTION ===\n```python\n{best_sol}\n```\n"
            )
            calls += 1
            cand = _extract_code(client.generate(refine_prompt, usage=trace.usage))
            if cand:
                c_score, c_ok, _ = self._eval_candidate(cand, tests)
                c_audits = len(_audit_solution(cand, row.instruction_prompt))
                if c_ok and c_score >= best_score and c_audits < best_audits:
                    best_sol = cand

        trace.final_solution = best_sol
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
