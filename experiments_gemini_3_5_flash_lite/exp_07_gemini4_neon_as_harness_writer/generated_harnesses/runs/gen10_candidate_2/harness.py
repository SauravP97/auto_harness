import ast
from dataclasses import dataclass, field
import difflib
import re
import sys
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


_MOCK_ARTIFACT_NAMES = {"MagicMock", "Mock", "AsyncMock", "NonCallableMock"}
_STDLIB_NAMES = getattr(sys, "stdlib_module_names", frozenset())

_TEST_RUNNER_EPILOGUE = r'''
import os as _r_os
import sys as _r_sys
import tempfile as _r_tempfile
import traceback as _r_tb
import unittest as _r_ut


class _HarnessResult(_r_ut.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_names = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_names.append(getattr(test, "_testMethodName", str(test)))


def _harness_tname(_t):
    return getattr(_t, "_testMethodName", str(_t))


def _harness_clip(_tb):
    if len(_tb) <= 1050:
        return _tb
    return _tb[:360] + "\n... (middle truncated) ...\n" + _tb[-650:]


def _harness_run_tests():
    _loader = _r_ut.TestLoader()
    _suite = _r_ut.TestSuite()
    for _obj in list(globals().values()):
        if isinstance(_obj, type) and issubclass(_obj, _r_ut.TestCase) and _obj is not _r_ut.TestCase:
            _suite.addTests(_loader.loadTestsFromTestCase(_obj))
    _orig_cwd = _r_os.getcwd()
    with _r_tempfile.TemporaryDirectory() as _tmp:
        _r_os.chdir(_tmp)
        try:
            if _suite.countTestCases() > 0:
                _res = _r_ut.TextTestRunner(
                    stream=_r_sys.stderr,
                    verbosity=0,
                    resultclass=_HarnessResult,
                ).run(_suite)
                _ran = _res.testsRun
                _failed = len(_res.failures)
                _errors = len(_res.errors)
                _skipped = len(getattr(_res, "skipped", ()))
                _passed = len(_res.passed_names)
                if _ran == 0 or (_passed == 0 and _failed == 0 and _errors == 0):
                    _r_sys.stderr.write(
                        "No meaningful unittest methods executed.\n"
                        "PASS_TESTS:\nFAIL_TESTS:\nERROR_TESTS:\n"
                        "TEST_SUMMARY: ran=0 passed=0 failed=0 errors=1\n"
                    )
                    _r_sys.exit(1)
                if not _res.wasSuccessful() or _skipped == _ran:
                    _parts = []
                    for _t, _tb in _res.errors[:4]:
                        _parts.append(f"=== ERROR {_harness_tname(_t)} ===\n{_harness_clip(_tb)}")
                    for _t, _tb in _res.failures[:4]:
                        _parts.append(f"=== FAIL {_harness_tname(_t)} ===\n{_harness_clip(_tb)}")
                    _fail_names = [_harness_tname(_t) for _t, _ in _res.failures]
                    _err_names = [_harness_tname(_t) for _t, _ in _res.errors]
                    _r_sys.stderr.write("\n".join(_parts) + "\n")
                    _r_sys.stderr.write(f"PASS_TESTS: {','.join(_res.passed_names)}\n")
                    _r_sys.stderr.write(f"FAIL_TESTS: {','.join(_fail_names)}\n")
                    _r_sys.stderr.write(f"ERROR_TESTS: {','.join(_err_names)}\n")
                    _r_sys.stderr.write(
                        f"TEST_SUMMARY: ran={_ran} passed={_passed} failed={_failed} errors={_errors}\n"
                    )
                    _r_sys.exit(1)
            else:
                _fns = [
                    (_n, _f)
                    for _n, _f in list(globals().items())
                    if _n.startswith("test_") and callable(_f)
                ]
                if not _fns:
                    _r_sys.stderr.write(
                        "No test functions found.\n"
                        "PASS_TESTS:\nFAIL_TESTS:\nERROR_TESTS:\n"
                        "TEST_SUMMARY: ran=0 passed=0 failed=0 errors=1\n"
                    )
                    _r_sys.exit(1)
                _pass_names, _fail_names, _err_names, _parts = [], [], [], []
                for _n, _f in _fns:
                    try:
                        _f()
                        _pass_names.append(_n)
                    except AssertionError:
                        _fail_names.append(_n)
                        _parts.append(f"=== FAIL {_n} ===\n{_harness_clip(_r_tb.format_exc())}")
                    except Exception:
                        _err_names.append(_n)
                        _parts.append(f"=== ERROR {_n} ===\n{_harness_clip(_r_tb.format_exc())}")
                if _fail_names or _err_names:
                    _r_sys.stderr.write("\n".join(_parts[:5]) + "\n")
                    _r_sys.stderr.write(f"PASS_TESTS: {','.join(_pass_names)}\n")
                    _r_sys.stderr.write(f"FAIL_TESTS: {','.join(_fail_names)}\n")
                    _r_sys.stderr.write(f"ERROR_TESTS: {','.join(_err_names)}\n")
                    _r_sys.stderr.write(
                        f"TEST_SUMMARY: ran={len(_fns)} passed={len(_pass_names)} "
                        f"failed={len(_fail_names)} errors={len(_err_names)}\n"
                    )
                    _r_sys.exit(1)
        finally:
            try:
                import matplotlib.pyplot as _r_plt
                _r_plt.close("all")
            except Exception:
                pass
            _r_os.chdir(_orig_cwd)


_harness_run_tests()
'''


@dataclass
class _StarterContract:
    func_name: str = "task_func"
    starter_imports: dict[str, str] = field(default_factory=dict)
    starter_constants: list[str] = field(default_factory=list)


@dataclass
class _TestOutcome:
    all_passed: bool = False
    ran_ok: bool = False
    ran: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    passed_tests: set[str] = field(default_factory=set)
    failed_tests: set[str] = field(default_factory=set)
    error_tests: set[str] = field(default_factory=set)
    raw_output: str = ""

    @property
    def score(self) -> tuple[int, int, int, int, int]:
        """Higher is better: all_passed, ran_ok, -errors, -(failed+errors), passed."""
        if self.all_passed:
            return (1, 1, 0, 0, max(1, self.passed))
        if not self.ran_ok or self.ran <= 0:
            return (0, 0, -999999, -999999, 0)
        return (0, 1, -self.errors, -(self.failed + self.errors), self.passed)


def _truncate_text(text: str, max_chars: int) -> str:
    if not text or len(text) <= max_chars:
        return text or ""
    cut = text.rfind("\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = max_chars
    return text[:cut] + "\n... (truncated)"


def _is_valid_python(code: str) -> bool:
    if not code or not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _extract_code_safe(raw_text: str) -> str:
    code = extract_python_code(raw_text or "")
    if _is_valid_python(code):
        return code
    for block in reversed(re.findall(r"```(?:python)?\s*\n(.*?)```", raw_text or "", re.S | re.I)):
        cand = block.strip()
        if _is_valid_python(cand):
            return cand
    return code


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if (
        not isinstance(test, ast.Compare)
        or len(test.ops) != 1
        or len(test.comparators) != 1
        or not isinstance(test.ops[0], ast.Eq)
    ):
        return False
    left, right = test.left, test.comparators[0]
    is_name = lambda n: isinstance(n, ast.Name) and n.id == "__name__"
    is_main = lambda n: isinstance(n, ast.Constant) and n.value == "__main__"
    return (is_name(left) and is_main(right)) or (is_main(left) and is_name(right))


def _extract_starter_contract(instruction_prompt: str, fallback_code: str = "") -> _StarterContract:
    contract = _StarterContract()
    text = instruction_prompt or ""
    anchor = re.search(r"starting with\s*:\s*", text, flags=re.IGNORECASE)
    region = text[anchor.end():] if anchor else text
    fences = list(re.finditer(r"```(?:python)?\s*\n", region, flags=re.IGNORECASE))

    if fences:
        remainder = region[fences[-1].end():]
        close = re.search(r"\n`{2,3}\s*(?:\n|$)", remainder)
        block = (remainder[:close.start()] if close else remainder).strip("\n")
        if block:
            candidates = [block]
            if block.rstrip().endswith(":"):
                candidates.append(block.rstrip() + "\n    pass\n")
            for cand in candidates:
                try:
                    tree = ast.parse(cand)
                    for node in tree.body:
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                bound = alias.asname or alias.name.split(".")[0]
                                stmt = f"import {alias.name}" + (
                                    f" as {alias.asname}" if alias.asname else ""
                                )
                                contract.starter_imports[bound] = stmt
                        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                            for alias in node.names:
                                if alias.name != "*":
                                    bound = alias.asname or alias.name
                                    mod = node.module or ""
                                    stmt = f"from {mod} import {alias.name}" + (
                                        f" as {alias.asname}" if alias.asname else ""
                                    )
                                    contract.starter_imports[bound] = stmt
                        elif isinstance(node, ast.Assign):
                            for t in node.targets:
                                if isinstance(t, ast.Name) and not t.id.startswith("__"):
                                    if t.id not in contract.starter_constants:
                                        contract.starter_constants.append(t.id)
                        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                            if not node.target.id.startswith("__"):
                                if node.target.id not in contract.starter_constants:
                                    contract.starter_constants.append(node.target.id)
                        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            contract.func_name = node.name
                    break
                except SyntaxError:
                    continue

    fn_matches = re.findall(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", text, flags=re.M)
    if fn_matches:
        contract.func_name = fn_matches[-1]
    elif contract.func_name == "task_func" and fallback_code:
        try:
            ftree = ast.parse(fallback_code)
            funcs = [
                n.name
                for n in ftree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if "task_func" in funcs:
                contract.func_name = "task_func"
            elif funcs:
                contract.func_name = funcs[-1]
        except SyntaxError:
            pass

    return contract


def _find_starter_clues(code: str, contract: _StarterContract) -> tuple[list[str], list[str]]:
    """Return (unused_param_clues, unused_starter_symbol_clues) as soft diagnostics."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return [], []

    all_loads: set[str] = set()
    fn_loads: set[str] = set()
    target_fn = None

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                all_loads.add(sub.id)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == contract.func_name
            ):
                target_fn = node
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    fn_loads.add(sub.id)

    unused_params: list[str] = []
    if target_fn is not None:
        params = [
            a.arg
            for a in (target_fn.args.posonlyargs + target_fn.args.args + target_fn.args.kwonlyargs)
            if a.arg not in ("self", "cls") and not a.arg.startswith("_")
        ]
        body_loads = {
            sub.id
            for stmt in target_fn.body
            for sub in ast.walk(stmt)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
        }
        for p in params:
            if p not in body_loads:
                unused_params.append(f"Unused function parameter `{p}` in `{contract.func_name}`.")

    other_clues: list[str] = []
    for sym, stmt in contract.starter_imports.items():
        if sym not in all_loads:
            other_clues.append(f"Unused starter import `{sym}` (from `{stmt}`).")
    for const in contract.starter_constants:
        if const not in fn_loads:
            other_clues.append(f"Unused starter constant `{const}`.")

    return unused_params, other_clues


def _ast_behavior_signature(code: str) -> str:
    """AST signature ignoring comments and docstrings to detect non-trivial code differences."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return (code or "").strip()

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    return ast.dump(tree, include_attributes=False)


def _blank_main_and_extract_future(code: str) -> tuple[list[str], str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], code

    lines = code.splitlines()
    future_lines: list[str] = []
    blank_ranges: list[tuple[int, int]] = []

    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            start = node.lineno - 1
            end = getattr(node, "end_lineno", node.lineno)
            future_lines.append("\n".join(lines[start:end]))
            blank_ranges.append((start, end))
        elif _is_main_guard(node):
            start = node.lineno - 1
            end = getattr(node, "end_lineno", node.lineno)
            blank_ranges.append((start, end))

    for start, end in blank_ranges:
        for idx in range(start, min(end, len(lines))):
            lines[idx] = ""

    return future_lines, "\n".join(lines)


def _check_standalone(
    code: str,
    contract: _StarterContract,
    instruction_prompt: str,
) -> tuple[bool, str]:
    if not code or not code.strip():
        return False, "Empty solution code."
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    top_defined: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_defined.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    top_defined.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top_defined.add(node.target.id)

    errs: list[str] = []
    if contract.func_name and contract.func_name not in top_defined:
        errs.append(f"Missing expected top-level definition '{contract.func_name}'.")
    for const_name in contract.starter_constants:
        if const_name not in top_defined:
            errs.append(f"Missing starter constant '{const_name}'.")

    prompt_text = instruction_prompt or ""
    leaked = sorted(
        {
            n.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Name)
            and n.id in _MOCK_ARTIFACT_NAMES
            and n.id not in prompt_text
        }
    )
    if leaked:
        errs.append(f"Solution references test/mock artifact(s): {', '.join(leaked)}.")

    if errs:
        return False, "StaticContractError:\n- " + "\n- ".join(errs)

    sol_futures, sol_body = _blank_main_and_extract_future(code)
    hdr = "\n".join(dict.fromkeys(sol_futures))
    script = f'{hdr}\nimport os as _ho\n_ho.environ.setdefault("MPLBACKEND", "Agg")\n{sol_body}\n'
    return run_python_sandbox(script, timeout_sec=10)


def _sanitize_and_validate_tests(test_code: str, func_name: str) -> tuple[bool, str, str]:
    if not test_code or not test_code.strip():
        return False, "", "Empty test code"
    try:
        tree = ast.parse(test_code)
    except SyntaxError as exc:
        return False, "", f"Test syntax error: {exc}"

    cleaned_body: list[ast.stmt] = []
    for node in tree.body:
        if _is_main_guard(node):
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            continue
        if isinstance(node, ast.ImportFrom) and any(a.name == func_name for a in node.names):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Attribute) and fn.attr in ("main", "exit", "_exit"):
                continue
            if isinstance(fn, ast.Name) and fn.id in ("main", "exit", "quit"):
                continue
        cleaned_body.append(node)

    tree.body = cleaned_body

    references_target = False
    test_count = 0
    assertion_count = 0

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            is_tc = any(
                (isinstance(b, ast.Name) and "TestCase" in b.id)
                or (isinstance(b, ast.Attribute) and "TestCase" in b.attr)
                for b in node.bases
            )
            if is_tc:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name.startswith("test_"):
                        test_count += 1
        elif isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            test_count += 1

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "_exit":
                return False, "", "Tests must not call os._exit"
        if isinstance(node, ast.Name) and node.id == func_name:
            references_target = True
        elif isinstance(node, ast.Attribute) and node.attr == func_name:
            references_target = True
        if isinstance(node, ast.Assert):
            assertion_count += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and (fn.attr.startswith("assert") or fn.attr == "fail"):
                assertion_count += 1
            elif isinstance(fn, ast.Name) and fn.id.startswith("assert"):
                assertion_count += 1

    if not references_target:
        return False, "", f"Tests do not reference '{func_name}'"
    if test_count < 1:
        return False, "", "No test methods or test_* functions found"
    if assertion_count < 2:
        return False, "", f"Insufficient assertions ({assertion_count})"

    try:
        return True, ast.unparse(tree), ""
    except Exception as exc:
        return False, "", f"Failed to unparse tests: {exc}"


def _parse_name_list(text: str, prefix: str) -> set[str]:
    matches = re.findall(rf"^{prefix}:\s*(.*)$", text or "", flags=re.MULTILINE)
    if not matches:
        return set()
    raw = matches[-1].strip()
    return {item.strip() for item in raw.split(",") if item.strip()} if raw else set()


def _run_blind_tests(solution_code: str, test_code: str) -> _TestOutcome:
    sol_futures, sol_body = _blank_main_and_extract_future(solution_code)
    test_futures, test_body = _blank_main_and_extract_future(test_code)
    hdr = "\n".join(dict.fromkeys(sol_futures + test_futures))
    script = (
        f'{hdr}\nimport os as _ho\n_ho.environ.setdefault("MPLBACKEND", "Agg")\n'
        f"{sol_body}\n\n# --- INDEPENDENT SPECIFICATION TESTS ---\n{test_body}\n{_TEST_RUNNER_EPILOGUE}"
    )
    ok, err = run_python_sandbox(script, timeout_sec=15)
    if ok:
        return _TestOutcome(all_passed=True, ran_ok=True, ran=1, passed=1)

    outcome = _TestOutcome(all_passed=False, raw_output=err or "")
    matches = re.findall(
        r"TEST_SUMMARY:\s*ran=(\d+)\s+passed=(\d+)\s+failed=(\d+)\s+errors=(\d+)",
        err or "",
    )
    if matches:
        ran, passed, failed, errors = (int(x) for x in matches[-1])
        if ran > 0:
            outcome.ran_ok = True
            outcome.ran = ran
            outcome.passed = passed
            outcome.failed = failed
            outcome.errors = errors
            outcome.passed_tests = _parse_name_list(err, "PASS_TESTS")
            outcome.failed_tests = _parse_name_list(err, "FAIL_TESTS")
            outcome.error_tests = _parse_name_list(err, "ERROR_TESTS")
    return outcome


def _compute_diff(code_a: str, code_b: str, max_chars: int = 2000) -> str:
    diff_lines = list(
        difflib.unified_diff(
            (code_a or "").splitlines(),
            (code_b or "").splitlines(),
            fromfile="Candidate_A",
            tofile="Candidate_B",
            lineterm="",
            n=2,
        )
    )
    return _truncate_text("\n".join(diff_lines), max_chars) if diff_lines else "(No textual diff)"


def _parse_verdict(raw_text: str) -> str:
    for line in (raw_text or "").splitlines()[:12]:
        cleaned = line.replace("*", "").replace("#", "").replace("`", "").strip()
        match = re.search(r"VERDICT\s*:\s*(TEST_BUG|FIX_SOLUTION)\b", cleaned, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return "FIX_SOLUTION"


def _parse_selection(raw_text: str) -> str:
    for line in (raw_text or "").splitlines()[:12]:
        cleaned = line.replace("*", "").replace("#", "").replace("`", "").strip()
        match = re.search(
            r"SELECT\s*:\s*(?:CANDIDATE\s+)?([AB])\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).upper()
    return ""


class BlindDualSelectHarness(AgenticHarness):
    """Dual independent drafts verified by blind specification tests, with spec-grounded tie-breaking and regression-safe repair."""

    MAX_CALLS = 4

    def _get_api_docs(self, row: DataSetRow) -> tuple[str, str]:
        libs = parse_libs_field(row.libs)
        if not libs:
            return "", ""
        third_party = [lib for lib in libs if lib.split(".")[0] not in _STDLIB_NAMES]
        try:
            docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
        except Exception:
            return "", ""
        if not docs:
            return "", ""
        draft_docs = _truncate_text(docs, 2200)
        test_docs = _truncate_text(docs, 950) if third_party else ""
        return draft_docs, test_docs

    def _draft_a_prompt(self, instruction_prompt: str, api_docs: str) -> str:
        api_blk = (
            f"\nInstalled library API reference (use compatible signatures):\n{api_docs}\n"
            if api_docs
            else ""
        )
        return (
            "Write a complete, self-contained Python solution (with all required imports) for the task below.\n"
            "Carefully follow these rules:\n"
            "1. Keep the exact starter imports, constants, and function signature. Treat every starter import, "
            "constant, and parameter as a strong clue to expected input types and behavior.\n"
            "2. Satisfy every literal specification requirement: return types, tuple order, exact names/columns/"
            "labels/strings, explicitly requested exceptions, and any doctest examples.\n"
            "3. Stay strictly faithful to the specification: do NOT add unrequested transformations (such as "
            "extra rounding or stripping), do NOT hardcode unrequested library parameters, do NOT add "
            "undocumented status/attribute checks or extra kwargs on external or mocked objects, and do NOT "
            "hide real errors with broad `except Exception` blocks unless specified.\n"
            "4. Use APIs compatible with the installed library versions.\n"
            f"Return ONLY one complete ```python ... ``` code block.\n{api_blk}\n"
            f"Task:\n{instruction_prompt}\n"
        )

    def _draft_b_prompt(self, instruction_prompt: str, api_docs: str) -> str:
        api_blk = (
            f"\nInstalled library API reference (use compatible signatures):\n{api_docs}\n"
            if api_docs
            else ""
        )
        return (
            "Write an independent, edge-case-resilient, self-contained Python solution for the task below.\n"
            "Before coding, carefully re-read the specification and starter code to avoid subtle pitfalls:\n"
            "1. Infer exact input types and roles from every starter import, constant, and function parameter.\n"
            "2. Handle broad or underspecified input formats flexibly (e.g., varied date/time/string/path/"
            "container formats when format is unspecified) as well as empty, missing, or single-element cases.\n"
            "3. Verify exact output structure (DataFrame orientation/index/columns, return types, exact required "
            "labels/strings/exceptions) and installed library API behavior.\n"
            "4. Stay strictly faithful to the specification: do NOT add unrequested rounding/stripping, "
            "unrequested hardcoded library parameters, undocumented attribute/status checks on external/mocked "
            "objects, or silent broad `except` blocks that suppress real errors.\n"
            f"Return ONLY one complete ```python ... ``` code block.\n{api_blk}\n"
            f"Task:\n{instruction_prompt}\n"
        )

    def _blind_test_prompt(self, instruction_prompt: str, func_name: str, test_api_docs: str) -> str:
        api_blk = (
            f"\nInstalled library API reference (use ONLY valid imports/APIs):\n{test_api_docs}\n"
            if test_api_docs
            else ""
        )
        return (
            f"Write a concise `unittest.TestCase` test suite (4-5 `test_*` methods) to independently verify "
            f"`{func_name}` strictly against the Task Specification and starter code below.\n"
            "Requirements:\n"
            "1. Inspect the starter imports, constants, and signature carefully to determine exact calling conventions.\n"
            "2. Cover normal behavior (including any doctest example verbatim if provided), exact return types, "
            "shapes/counts, required names/labels/strings, boundary cases (empty/single/varied valid input formats "
            "when not fixed by the spec), and explicitly specified exceptions.\n"
            f"3. `{func_name}` is already defined in globals: do NOT redefine or import it. No `unittest.main()` or `sys.exit()`.\n"
            "4. Never make real network calls: mock external/network calls minimally with `unittest.mock.patch`, "
            "use `tempfile.TemporaryDirectory()` for files, and keep tests fast.\n"
            "5. Assert ONLY requirements explicitly stated or directly implied by the specification. Do NOT assert "
            "undocumented exceptions, undocumented exact error text, undocumented plot styling, or unseeded randomness.\n"
            f"Return ONLY one ```python ... ``` code block.\n{api_blk}\n"
            f"Task Specification:\n{instruction_prompt}\n"
        )

    def _tie_break_prompt(
        self,
        instruction_prompt: str,
        cand_a: str,
        cand_b: str,
        diff_text: str,
        clues_a: list[str],
        clues_b: list[str],
        both_passed: bool,
    ) -> str:
        status_line = (
            "Both Candidate A and Candidate B passed all independent specification tests."
            if both_passed
            else "Both Candidate A and Candidate B are valid runnable solutions."
        )
        clue_lines: list[str] = []
        if clues_a:
            clue_lines.append("Candidate A unused starter symbols: " + "; ".join(clues_a))
        if clues_b:
            clue_lines.append("Candidate B unused starter symbols: " + "; ".join(clues_b))
        clue_blk = ("\nStatic Notes:\n" + "\n".join(f"- {c}" for c in clue_lines) + "\n") if clue_lines else ""

        return (
            f"{status_line}\n"
            "Compare Candidate A and Candidate B strictly against the Task Specification and select the SINGLE "
            "more faithful, reliable implementation.\n"
            "Prefer the candidate that:\n"
            "1. Satisfies every literal specification requirement (types, names, orientation, exceptions, doctests).\n"
            "2. Faithfully uses all starter parameters, constants, and imports according to their intended roles.\n"
            "3. Handles underspecified input formats and edge cases cleanly without brittle assumptions.\n"
            "4. Avoids unrequested transformations (e.g., extra rounding/stripping), unrequested hardcoded library "
            "parameters, undocumented status/attribute checks on external/mocked objects, or broad error suppression.\n"
            "Respond with ONLY:\n"
            "SELECT: A  (or SELECT: B)\n"
            "Reason: <one concise sentence grounded in the specification>\n"
            f"{clue_blk}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Unified Diff (Candidate_A -> Candidate_B):\n```diff\n{diff_text}\n```\n\n"
            f"Candidate A:\n```python\n{_truncate_text(cand_a, 2400)}\n```\n\n"
            f"Candidate B:\n```python\n{_truncate_text(cand_b, 2400)}\n```\n"
        )

    def _repair_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        test_code: str,
        outcome: _TestOutcome,
        clues: list[str],
    ) -> str:
        api_blk = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        clue_blk = (
            "\nStarter Symbol Notes (verify whether any unused symbol indicates a misunderstood requirement):\n"
            + "\n".join(f"- {c}" for c in clues)
            + "\n"
            if clues
            else ""
        )
        ledger = []
        if outcome.passed_tests:
            ledger.append(f"- PASSING tests (preserve behavior): {', '.join(sorted(outcome.passed_tests))}")
        if outcome.error_tests:
            ledger.append(f"- CRASHING tests (runtime errors): {', '.join(sorted(outcome.error_tests))}")
        if outcome.failed_tests:
            ledger.append(f"- FAILING assertions: {', '.join(sorted(outcome.failed_tests))}")
        ledger_blk = ("\nVerification Ledger:\n" + "\n".join(ledger) + "\n") if ledger else ""

        return (
            "An independently generated specification test suite failed against the current solution.\n"
            "Treat the test suite as potentially flawed, and diagnose every failure strictly against the Task Specification:\n"
            "- If the solution has a genuine bug, crash, API mismatch, unhandled input format/edge case, missed "
            "requirement, unrequested transformation (e.g., extra rounding), or overly rigid check on external/mocked "
            "objects, start with `VERDICT: FIX_SOLUTION` and output the complete corrected solution while preserving passing tests.\n"
            "- If the solution is already strictly faithful to the specification and every failure is caused solely "
            "by a bug or undocumented assumption in the test suite, start with `VERDICT: TEST_BUG` and return the "
            "original solution unchanged.\n"
            "Never add test-only mock checks (`MagicMock`/`Mock`).\n"
            "Format:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n"
            "Brief one-sentence reason.\n"
            "```python\n<complete self-contained solution>\n```\n"
            f"{api_blk}{ledger_blk}{clue_blk}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Independent Test Suite:\n```python\n{_truncate_text(test_code, 2600)}\n```\n\n"
            f"Failure Output:\n```\n{_truncate_text(outcome.raw_output, 2100)}\n```\n"
        )

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="BlindDualSelectHarness",
        )
        api_docs, test_api_docs = self._get_api_docs(row)
        contract = _extract_starter_contract(row.instruction_prompt)
        calls = 0

        # Call 1: Direct spec-faithful draft (Candidate A)
        raw_a = client.generate(self._draft_a_prompt(row.instruction_prompt, api_docs), usage=trace.usage)
        calls += 1
        cand_a = _extract_code_safe(raw_a)
        contract = _extract_starter_contract(row.instruction_prompt, cand_a)
        ok_a, err_a = _check_standalone(cand_a, contract, row.instruction_prompt)

        # Call 2: Independent edge-case-resilient draft (Candidate B)
        raw_b = client.generate(self._draft_b_prompt(row.instruction_prompt, api_docs), usage=trace.usage)
        calls += 1
        cand_b = _extract_code_safe(raw_b)
        ok_b, err_b = _check_standalone(cand_b, contract, row.instruction_prompt)

        valid: list[str] = []
        for cand, ok, err, tag in ((cand_a, ok_a, err_a, "candA"), (cand_b, ok_b, err_b, "candB")):
            if ok:
                if all(cand.strip() != v.strip() for v in valid):
                    valid.append(cand)
            else:
                trace.error_history.append(f"[{tag}_standalone] {err[:450]}")

        # Fallback standalone repair if both drafts failed static/import verification
        if not valid and calls < self.MAX_CALLS:
            broken = cand_a if _is_valid_python(cand_a) else (cand_b or cand_a)
            broken_err = err_a if broken == cand_a else err_b
            api_blk = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
            p_fix = (
                "Fix the static/import error below while strictly obeying the specification and starter signature.\n"
                f"Return ONLY one ```python ... ``` block.\n{api_blk}\n"
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Code:\n```python\n{broken}\n```\n\nError:\n{_truncate_text(broken_err, 1600)}\n"
            )
            repaired = _extract_code_safe(client.generate(p_fix, usage=trace.usage))
            calls += 1
            ok_r, err_r = _check_standalone(repaired, contract, row.instruction_prompt)
            if ok_r:
                valid.append(repaired)
            else:
                trace.error_history.append(f"[repair_standalone] {err_r[:450]}")

        if not valid:
            trace.final_solution = cand_a or cand_b
            trace.turns_used = calls
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        # Compute soft starter-symbol clues for each valid candidate
        clue_info: list[tuple[list[str], list[str]]] = [
            _find_starter_clues(cand, contract) for cand in valid
        ]

        # Call 3: Blind independent specification tests (only if we can select or still have repair budget)
        test_code = ""
        outcomes: list[_TestOutcome] = []
        if calls < self.MAX_CALLS and (len(valid) >= 2 or calls <= 2):
            raw_tests = client.generate(
                self._blind_test_prompt(row.instruction_prompt, contract.func_name, test_api_docs),
                usage=trace.usage,
            )
            calls += 1
            t_valid, cleaned_tests, t_reason = _sanitize_and_validate_tests(
                _extract_code_safe(raw_tests), contract.func_name
            )
            if t_valid:
                test_code = cleaned_tests
                for idx, cand in enumerate(valid):
                    out = _run_blind_tests(cand, test_code)
                    outcomes.append(out)
                    if not out.all_passed:
                        trace.error_history.append(
                            f"[blind_test_c{idx}] score={out.score} {out.raw_output[:450]}"
                        )
            else:
                trace.error_history.append(f"[call{calls}_invalid_tests] {t_reason}")

        # Rank candidates: test score first, then fewest unused params, then fewest unused starter symbols
        def _rank_key(idx: int) -> tuple:
            sc = outcomes[idx].score if idx < len(outcomes) else (0, 0, 0, 0, 0)
            up, uo = clue_info[idx]
            return (*sc, -len(up), -len(uo))

        ranked_indices = sorted(range(len(valid)), key=_rank_key, reverse=True)
        best_idx = ranked_indices[0]
        best_sol = valid[best_idx]
        best_outcome = outcomes[best_idx] if outcomes else _TestOutcome()

        passed_indices = [i for i, o in enumerate(outcomes) if o.all_passed]

        # Call 4 Decision Logic
        if len(passed_indices) == 1:
            # Clear single passing winner — preserve immediately without unnecessary rewrite
            best_sol = valid[passed_indices[0]]

        elif len(passed_indices) == 2 and calls < self.MAX_CALLS:
            # Both candidates passed blind tests: adjudicate strictly on spec faithfulness if behavior differs
            sig_a = _ast_behavior_signature(valid[0])
            sig_b = _ast_behavior_signature(valid[1])
            if sig_a != sig_b:
                diff_text = _compute_diff(valid[0], valid[1])
                raw_judge = client.generate(
                    self._tie_break_prompt(
                        row.instruction_prompt,
                        valid[0],
                        valid[1],
                        diff_text,
                        clue_info[0][0] + clue_info[0][1],
                        clue_info[1][0] + clue_info[1][1],
                        both_passed=True,
                    ),
                    usage=trace.usage,
                    max_output_tokens=384,
                )
                calls += 1
                sel = _parse_selection(raw_judge)
                if sel == "A":
                    best_sol = valid[0]
                elif sel == "B":
                    best_sol = valid[1]

        elif len(passed_indices) == 0 and calls < self.MAX_CALLS:
            if test_code and best_outcome.ran_ok:
                # Tests actually executed and revealed failures: run ledger-guided diagnostic repair
                best_clues = clue_info[best_idx][0] + clue_info[best_idx][1]
                raw_repair = client.generate(
                    self._repair_prompt(
                        row.instruction_prompt,
                        api_docs,
                        best_sol,
                        test_code,
                        best_outcome,
                        best_clues,
                    ),
                    usage=trace.usage,
                )
                calls += 1
                verdict = _parse_verdict(raw_repair)
                synth = _extract_code_safe(raw_repair)

                if verdict != "TEST_BUG" and _is_valid_python(synth) and synth.strip() != best_sol.strip():
                    ok_s, err_s = _check_standalone(synth, contract, row.instruction_prompt)
                    if ok_s:
                        s_out = _run_blind_tests(synth, test_code)
                        regressed = best_outcome.passed_tests - s_out.passed_tests
                        if s_out.all_passed or (
                            s_out.score > best_outcome.score
                            and s_out.errors <= best_outcome.errors
                            and not regressed
                        ):
                            best_sol = synth
                        else:
                            trace.error_history.append(
                                f"[call4_no_improve] score={s_out.score} {s_out.raw_output[:400]}"
                            )
                    else:
                        trace.error_history.append(f"[call4_standalone] {err_s[:450]}")

            elif len(valid) == 2:
                # Blind tests could not load/execute: adjudicate between A and B without corrupting code
                sig_a = _ast_behavior_signature(valid[0])
                sig_b = _ast_behavior_signature(valid[1])
                if sig_a != sig_b:
                    diff_text = _compute_diff(valid[0], valid[1])
                    raw_judge = client.generate(
                        self._tie_break_prompt(
                            row.instruction_prompt,
                            valid[0],
                            valid[1],
                            diff_text,
                            clue_info[0][0] + clue_info[0][1],
                            clue_info[1][0] + clue_info[1][1],
                            both_passed=False,
                        ),
                        usage=trace.usage,
                        max_output_tokens=384,
                    )
                    calls += 1
                    sel = _parse_selection(raw_judge)
                    if sel == "A":
                        best_sol = valid[0]
                    elif sel == "B":
                        best_sol = valid[1]

        trace.final_solution = best_sol
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace