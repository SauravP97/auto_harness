import ast
from dataclasses import dataclass, field
import re
import sys
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


_MOCK_ARTIFACT_NAMES = {"MagicMock", "Mock", "AsyncMock", "NonCallableMock"}

_TEST_RUNNER_EPILOGUE = r'''
import os as _r_os
import sys as _r_sys
import tempfile as _r_tempfile
import traceback as _r_tb
import unittest as _r_ut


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
                _res = _r_ut.TextTestRunner(stream=_r_sys.stderr, verbosity=1).run(_suite)
                _ran = _res.testsRun
                _failed = len(_res.failures)
                _errors = len(_res.errors)
                if _ran == 0:
                    _r_sys.stderr.write("No unittest methods executed.\nTEST_SUMMARY: ran=0 failed=0 errors=1\n")
                    _r_sys.exit(1)
                if not _res.wasSuccessful():
                    _parts = []
                    for _t, _tb in (_res.failures + _res.errors)[:5]:
                        _parts.append(f"=== {_t} ===\n{_tb[-1100:]}")
                    _r_sys.stderr.write("\n".join(_parts) + "\n")
                    _r_sys.stderr.write(f"TEST_SUMMARY: ran={_ran} failed={_failed} errors={_errors}\n")
                    _r_sys.exit(1)
            else:
                _fns = [
                    (_n, _f)
                    for _n, _f in list(globals().items())
                    if _n.startswith("test_") and callable(_f)
                ]
                if not _fns:
                    _r_sys.stderr.write("No test functions found.\nTEST_SUMMARY: ran=0 failed=0 errors=1\n")
                    _r_sys.exit(1)
                _failed_msgs = []
                _failed = 0
                _errors = 0
                for _n, _f in _fns:
                    try:
                        _f()
                    except AssertionError:
                        _failed += 1
                        _failed_msgs.append(f"=== {_n} ===\n{_r_tb.format_exc()[-1100:]}")
                    except Exception:
                        _errors += 1
                        _failed_msgs.append(f"=== {_n} ===\n{_r_tb.format_exc()[-1100:]}")
                if _failed_msgs:
                    _r_sys.stderr.write("\n".join(_failed_msgs[:5]) + "\n")
                    _r_sys.stderr.write(f"TEST_SUMMARY: ran={len(_fns)} failed={_failed} errors={_errors}\n")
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
    pos_args: list[str] = field(default_factory=list)
    kwonly_args: list[str] = field(default_factory=list)
    has_vararg: bool = False
    starter_imports: dict[str, str] = field(default_factory=dict)
    starter_constants: list[str] = field(default_factory=list)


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
    fenced = re.findall(
        r"```(?:python)?\s*\n(.*?)```",
        raw_text or "",
        flags=re.DOTALL | re.IGNORECASE,
    )
    for block in reversed(fenced):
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

    def _is_name_dunder(n: ast.AST) -> bool:
        return isinstance(n, ast.Name) and n.id == "__name__"

    def _is_main_str(n: ast.AST) -> bool:
        return isinstance(n, ast.Constant) and n.value == "__main__"

    return (_is_name_dunder(left) and _is_main_str(right)) or (
        _is_main_str(left) and _is_name_dunder(right)
    )


def _extract_starter_block(instruction_prompt: str) -> str:
    text = instruction_prompt or ""
    anchor = re.search(r"starting with\s*:\s*", text, flags=re.IGNORECASE)
    region = text[anchor.end():] if anchor else text
    fences = list(re.finditer(r"```(?:python)?\s*\n", region, flags=re.IGNORECASE))
    if not fences:
        return ""
    remainder = region[fences[-1].end():]
    close = re.search(r"\n`{2,3}\s*(?:\n|$)", remainder)
    return (remainder[:close.start()] if close else remainder).strip("\n")


def _extract_starter_contract(instruction_prompt: str, fallback_code: str = "") -> _StarterContract:
    contract = _StarterContract()
    raw_block = _extract_starter_block(instruction_prompt)

    tree = None
    if raw_block:
        candidates = [raw_block]
        stripped = raw_block.rstrip()
        if stripped.endswith(":"):
            candidates.append(stripped + "\n    pass\n")
        for cand in candidates:
            try:
                tree = ast.parse(cand)
                break
            except SyntaxError:
                continue

    if tree is not None:
        top_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    stmt = f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else "")
                    contract.starter_imports[bound] = stmt
            elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    mod = node.module or ""
                    stmt = f"from {mod} import {alias.name}" + (
                        f" as {alias.asname}" if alias.asname else ""
                    )
                    contract.starter_imports[bound] = stmt
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and not target.id.startswith("__"):
                        if target.id not in contract.starter_constants:
                            contract.starter_constants.append(target.id)
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and not node.target.id.startswith("__"):
                    if node.target.id not in contract.starter_constants:
                        contract.starter_constants.append(node.target.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                top_funcs.append(node)

        if top_funcs:
            fn = top_funcs[-1]
            contract.func_name = fn.name
            contract.pos_args = [a.arg for a in (fn.args.posonlyargs + fn.args.args)]
            contract.kwonly_args = [a.arg for a in fn.args.kwonlyargs]
            contract.has_vararg = fn.args.vararg is not None
            return contract

    matches = re.findall(
        r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(",
        instruction_prompt or "",
        flags=re.MULTILINE,
    )
    if matches:
        contract.func_name = matches[-1]
    elif fallback_code:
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


def _check_static_integrity(
    code: str,
    contract: _StarterContract,
    instruction_prompt: str,
) -> list[str]:
    """Check high-precision structural invariants without false-positive rejections."""
    errors: list[str] = []
    if not code or not code.strip():
        return ["Generated code is empty."]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]

    target_fn = None
    top_defined: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_defined.add(node.name)
            if node.name == contract.func_name:
                target_fn = node
        elif isinstance(node, ast.ClassDef):
            top_defined.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    top_defined.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top_defined.add(node.target.id)

    if target_fn is None:
        errors.append(f"Missing expected top-level function '{contract.func_name}'.")
    elif contract.pos_args or contract.kwonly_args:
        sol_pos = [a.arg for a in (target_fn.args.posonlyargs + target_fn.args.args)]
        sol_kwonly = [a.arg for a in target_fn.args.kwonlyargs]
        sol_required_pos = len(sol_pos) - len(target_fn.args.defaults)
        if not contract.has_vararg and sol_required_pos > len(contract.pos_args):
            errors.append(
                f"Function '{contract.func_name}' requires {sol_required_pos} positional args, "
                f"but starter signature has {len(contract.pos_args)} ({contract.pos_args})."
            )
        if target_fn.args.kwarg is None:
            actual_named = set(sol_pos + sol_kwonly)
            missing = [p for p in (contract.pos_args + contract.kwonly_args) if p not in actual_named]
            if missing:
                errors.append(
                    f"Function '{contract.func_name}' is missing starter parameter(s): {', '.join(missing)}."
                )

    for const_name in contract.starter_constants:
        if const_name not in top_defined:
            errors.append(f"Missing starter constant '{const_name}'.")

    prompt_text = instruction_prompt or ""
    leaked_mocks = sorted(
        {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
            and node.id in _MOCK_ARTIFACT_NAMES
            and node.id not in prompt_text
        }
    )
    if leaked_mocks:
        errors.append(
            f"Solution references test/mock artifact(s) not in specification: {', '.join(leaked_mocks)}."
        )

    return errors


def _detect_risk_signals(
    solution_code: str,
    contract: _StarterContract,
    instruction_prompt: str,
    test_code: str = "",
) -> tuple[list[str], list[str]]:
    """Detect deterministic, spec-relative blind-spot signals in a passing draft.

    Returns (probe_hints, starter_clues) where:
    - probe_hints guide a blind second-pass adversarial test suite (never leaking solution internals)
    - starter_clues aid diagnostic repair if tests fail
    """
    probe_hints: list[str] = []
    starter_clues: list[str] = []

    try:
        tree = ast.parse(solution_code)
    except SyntaxError:
        return probe_hints, starter_clues

    prompt_text = instruction_prompt or ""
    prompt_lower = prompt_text.lower()

    target_fn = None
    all_loads: set[str] = set()
    fn_loads: set[str] = set()

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                all_loads.add(sub.id)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == contract.func_name:
                target_fn = node
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    fn_loads.add(sub.id)

    # 1. Unused starter parameters, constants, or imports
    unused_params: list[str] = []
    if target_fn is not None:
        uses_locals = any(
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and sub.func.id in ("locals", "vars")
            for stmt in target_fn.body
            for sub in ast.walk(stmt)
        )
        if not uses_locals:
            body_loads = {
                sub.id
                for stmt in target_fn.body
                for sub in ast.walk(stmt)
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
            }
            params = [
                a.arg
                for a in (target_fn.args.posonlyargs + target_fn.args.args + target_fn.args.kwonlyargs)
                if a.arg not in ("self", "cls") and not a.arg.startswith("_")
            ]
            unused_params = [p for p in params if p not in body_loads]

    unused_imports = [
        (sym, stmt) for sym, stmt in contract.starter_imports.items() if sym not in all_loads
    ]
    unused_consts = [c for c in contract.starter_constants if c not in fn_loads]

    if unused_params:
        starter_clues.append(f"Unused parameter(s) in `{contract.func_name}`: {', '.join(unused_params)}.")
        probe_hints.append(
            f"Verify that changing parameter(s) ({', '.join(unused_params)}) actually produces the "
            "behavior specified by the prompt."
        )
    for sym, stmt in unused_imports:
        starter_clues.append(f"Unused starter import `{sym}` (from `{stmt}`).")
    for const in unused_consts:
        starter_clues.append(f"Unused starter constant `{const}`.")

    if unused_imports or unused_consts:
        syms = ", ".join([s for s, _ in unused_imports[:3]] + unused_consts[:2])
        probe_hints.append(
            f"Re-examine the starter imports/constants ({syms}) to verify expected input types, "
            "calling conventions, and edge cases implied by the specification."
        )

    # 2. Unrequested rounding
    calls_round = any(
        isinstance(n, ast.Call)
        and (
            (isinstance(n.func, ast.Name) and n.func.id == "round")
            or (isinstance(n.func, ast.Attribute) and n.func.attr == "round")
        )
        for n in ast.walk(tree)
    )
    mentions_rounding = any(
        kw in prompt_lower for kw in ("round", "decimal", "precision", "nearest", "2f", "digit")
    )
    if calls_round and not mentions_rounding:
        probe_hints.append(
            "Verify exact unrounded numeric precision in outputs (avoid loose tolerances that hide "
            "unrequested rounding)."
        )

    # 3. Rigid datetime parsing when prompt does not fix a timestamp format
    calls_rigid_dt = any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in ("fromisoformat", "strptime")
        for n in ast.walk(tree)
    )
    fixes_dt_format = any(tok in prompt_text for tok in ("%Y", "%m", "%d", "YYYY", "ISO", "iso"))
    if calls_rigid_dt and not fixes_dt_format:
        probe_hints.append(
            "Test varied valid date/timestamp string formats (including non-ISO formats) if the "
            "specification does not fix a single input format."
        )

    # 4. Reading string-literal keys/columns not mentioned in the prompt and not created locally
    written_keys: set[str] = set()
    read_keys: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Dict):
            for k in n.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    written_keys.add(k.value)
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str):
            key = n.slice.value
            if isinstance(n.ctx, ast.Store):
                written_keys.add(key)
            elif isinstance(n.ctx, ast.Load):
                read_keys.add(key)
    unquoted_keys = [
        k
        for k in sorted(read_keys)
        if len(k) >= 2
        and k not in written_keys
        and k.lower() not in prompt_lower
        and not k.startswith("_")
    ]
    if unquoted_keys:
        probe_hints.append(
            "If the specification does not mandate an exact input column/key name, test with a valid "
            "input using a different natural column/key name."
        )

    # 5. Rigid .status_code check or broad exception swallowing
    checks_status_code = any(
        isinstance(n, ast.Attribute) and n.attr == "status_code" for n in ast.walk(tree)
    )
    mentions_status = "status" in prompt_lower or "200" in prompt_text
    if checks_status_code and not mentions_status:
        probe_hints.append(
            "For mocked HTTP/network calls, test with minimal realistic mocks (without assuming "
            "undocumented response attributes beyond standard content/text and raise_for_status)."
        )

    has_broad_except = any(
        isinstance(n, ast.ExceptHandler)
        and (
            n.type is None
            or (isinstance(n.type, ast.Name) and n.type.id == "Exception")
        )
        for n in ast.walk(tree)
    )
    if has_broad_except and "exception" not in prompt_lower:
        probe_hints.append(
            "Verify that error/edge inputs propagate or report failures faithfully rather than "
            "silently returning wrong defaults."
        )

    # 6. Specification explicitly mandates exceptions, but initial test suite did not assert any
    spec_mentions_exc = bool(
        re.search(
            r"\braise(?:s|d)?\b|ValueError|TypeError|FileNotFoundError|KeyError|IndexError|"
            r"URLError|RequestException|DatabaseError",
            prompt_text,
        )
    )
    if spec_mentions_exc and test_code:
        if "assertRaises" not in test_code and "raises(" not in test_code:
            probe_hints.append(
                "Explicitly test every exception condition required by the specification using "
                "`self.assertRaises(...)`."
            )

    return probe_hints[:4], starter_clues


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


def _sanitize_and_validate_tests(test_code: str, func_name: str, min_assertions: int = 2) -> tuple[bool, str, str]:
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
        if isinstance(node, ast.ImportFrom):
            if any(alias.name == func_name for alias in node.names):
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
            if node.func.attr in ("_exit", "exit"):
                return False, "", "Tests must not call exit/_exit"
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
        return False, "", f"Tests do not reference target function '{func_name}'"
    if test_count < 1:
        return False, "", "No test methods or test_* functions found"
    if assertion_count < min_assertions:
        return False, "", f"Insufficient assertions ({assertion_count})"

    try:
        cleaned_code = ast.unparse(tree)
    except Exception as exc:
        return False, "", f"Failed to unparse sanitized tests: {exc}"

    return True, cleaned_code, ""


def _build_standalone_script(solution_code: str) -> str:
    sol_futures, sol_body = _blank_main_and_extract_future(solution_code)
    parts: list[str] = []
    if sol_futures:
        parts.append("\n".join(dict.fromkeys(sol_futures)))
    parts.append('import os as _h_os\n_h_os.environ.setdefault("MPLBACKEND", "Agg")\n')
    parts.append(sol_body)
    return "\n".join(parts)


def _build_test_script(solution_code: str, test_code: str) -> str:
    sol_futures, sol_body = _blank_main_and_extract_future(solution_code)
    test_futures, test_body = _blank_main_and_extract_future(test_code)
    all_futures = list(dict.fromkeys(sol_futures + test_futures))

    parts: list[str] = []
    if all_futures:
        parts.append("\n".join(all_futures))
    parts.append('import os as _h_os\n_h_os.environ.setdefault("MPLBACKEND", "Agg")\n')
    parts.append(sol_body)
    parts.append("\n# --- INDEPENDENT SPECIFICATION TESTS ---\n")
    parts.append(test_body)
    parts.append(_TEST_RUNNER_EPILOGUE)
    return "\n".join(parts)


def _parse_test_score(error_text: str) -> tuple[int, int, int, int]:
    """Higher tuple is better: (ran_ok, -(failed+errors), -errors, passed)."""
    matches = re.findall(
        r"TEST_SUMMARY:\s*ran=(\d+)\s+failed=(\d+)\s+errors=(\d+)",
        error_text or "",
    )
    if matches:
        ran, failed, errors = (int(x) for x in matches[-1])
        if ran > 0:
            bad = failed + errors
            passed = max(0, ran - bad)
            return (1, -bad, -errors, passed)
    return (0, -999999, -999999, 0)


def _parse_verdict(raw_text: str) -> str:
    for line in (raw_text or "").splitlines()[:12]:
        cleaned = line.replace("*", "").replace("#", "").replace("`", "").strip()
        match = re.search(
            r"VERDICT\s*:\s*(TEST_BUG|FIX_SOLUTION)\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).upper()
    return "FIX_SOLUTION"


class AdaptiveProbeVerifyHarness(AgenticHarness):
    """Spec-faithful drafting with adaptive risk-triggered probe verification and regression-guarded repair."""

    MAX_CALLS = 4

    def _get_selective_api_docs(self, row: DataSetRow) -> str:
        libs = parse_libs_field(row.libs)
        if not libs:
            return ""
        stdlib = getattr(sys, "stdlib_module_names", set())
        has_third_party = any(lib.split(".")[0] not in stdlib for lib in libs)
        if not has_third_party:
            return ""
        try:
            docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
            return _truncate_text(docs, 2200) if docs else ""
        except Exception:
            return ""

    def _draft_prompt(self, instruction_prompt: str, api_docs: str) -> str:
        api_section = ""
        if api_docs:
            api_section = (
                "\nInstalled library API reference (use signatures compatible with this environment):\n"
                f"{api_docs}\n"
            )
        return (
            "Write a complete, self-contained Python solution (with all required imports) for the task below.\n"
            "Before coding, carefully check:\n"
            "1. Keep the exact starter imports, constants, and function signature. Inspect every starter import, "
            "constant, and parameter as a strong cue to expected input types and behavior.\n"
            "2. Satisfy every explicit requirement literally: return types, tuple order, exact column/key/title/label "
            "names, filtering semantics, explicitly specified exceptions, and any doctest examples.\n"
            "3. Handle boundary cases and broad/underspecified input formats flexibly (e.g., empty/single inputs, "
            "varied date/string/container formats when not fixed by the specification).\n"
            "4. Stay strictly faithful to the specification: do NOT add unrequested transformations (such as extra "
            "rounding or stripping), do NOT add undocumented status/attribute checks or extra kwargs on external or "
            "mocked objects, and do NOT hide errors with broad `except Exception` blocks unless specified.\n"
            "5. Use only APIs compatible with the installed library versions.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task:\n{instruction_prompt}\n"
        )

    def _test_prompt(self, instruction_prompt: str, func_name: str) -> str:
        return (
            f"Write a concise `unittest.TestCase` test suite to independently verify `{func_name}` "
            "against ONLY the task specification and starter code below.\n"
            "Requirements:\n"
            "1. Inspect the starter signature, constants, and imports carefully to determine expected parameter "
            "types and calling conventions.\n"
            "2. Write 3 to 5 focused `test_*` methods covering:\n"
            "   - Normal inputs (including any doctest example from the prompt verbatim if provided).\n"
            "   - Explicit return types, shapes/lengths, exact required names/labels/values, and exact computation rules.\n"
            "   - Boundary cases (e.g., empty or minimal inputs) and explicitly specified exceptions.\n"
            f"3. Assume `{func_name}` is already defined in globals. Do NOT redefine or import `{func_name}`.\n"
            "4. Do NOT call `unittest.main()` or `sys.exit()`.\n"
            "5. Never make real network requests: mock external/network calls with `unittest.mock.patch` "
            "(keep mocks minimal and realistic), use `tempfile.TemporaryDirectory()` for files, and keep tests fast.\n"
            "6. Assert ONLY requirements explicitly stated or directly implied by the specification and starter code. "
            "Do NOT assert undocumented exact error messages, undocumented plot styles, or unseeded random outputs.\n"
            "Return ONLY one ```python ... ``` code block.\n\n"
            f"Task Specification:\n{instruction_prompt}\n"
        )

    def _probe_test_prompt(
        self,
        instruction_prompt: str,
        func_name: str,
        probe_hints: list[str],
    ) -> str:
        hint_lines = "\n".join(f"- {h}" for h in probe_hints)
        return (
            f"Write a focused `unittest.TestCase` edge-case & contract probe suite (2 to 4 `test_*` methods) "
            f"to independently stress-test `{func_name}` strictly against the Task Specification below.\n"
            "Focus your tests specifically on these high-risk specification areas:\n"
            f"{hint_lines}\n\n"
            "Strict test-design rules:\n"
            f"1. Assume `{func_name}` is already defined in globals. Do NOT redefine or import `{func_name}`.\n"
            "2. Do NOT call `unittest.main()` or `sys.exit()`.\n"
            "3. Never make real network requests: mock external/network calls with `unittest.mock.patch` "
            "using minimal realistic mocks, and use `tempfile.TemporaryDirectory()` for files.\n"
            "4. Assert ONLY behaviors clearly required or directly implied by the specification and starter code. "
            "Never invent undocumented column names, exact error strings, or plot styling.\n"
            "Return ONLY one ```python ... ``` code block.\n\n"
            f"Task Specification:\n{instruction_prompt}\n"
        )

    def _standalone_repair_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        error_text: str,
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        return (
            "The Python solution below failed integrity checks or standalone execution in the target environment.\n"
            "Fix every reported issue while strictly satisfying the task specification and starter signature.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Error Output:\n```\n{_truncate_text(error_text, 2000)}\n```\n"
        )

    def _diagnostic_repair_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        test_code: str,
        error_text: str,
        starter_clues: list[str],
        is_probe_failure: bool = False,
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        clue_section = ""
        if starter_clues:
            clue_section = (
                "\nStarter-Code Diagnostic Notes (check if any unused symbol reveals a misunderstood contract):\n"
                + "\n".join(f"- {c}" for c in starter_clues)
                + "\n"
            )
        context_line = (
            "The current solution already passed an initial specification test suite, but failed a targeted "
            "edge-case/contract probe suite below.\n"
            "Be especially careful not to break normal behavior or overfit to a flawed probe test.\n"
            if is_probe_failure
            else "An independently generated test suite failed when run against the current Python solution.\n"
        )
        return (
            f"{context_line}"
            "Treat the test suite as potentially flawed. Re-read the task specification word-for-word and inspect "
            "the traceback carefully:\n"
            "- If the solution has a genuine bug, crash, API mismatch, unhandled input format/edge case, missed "
            "specification requirement, unrequested transformation, or overly rigid check on external/mocked objects, "
            "start with `VERDICT: FIX_SOLUTION` and provide the complete corrected solution.\n"
            "- If the solution is already strictly faithful to the specification and the failure is caused solely by "
            "a bug or undocumented assumption in the test suite, start with `VERDICT: TEST_BUG` and return the "
            "original solution unchanged.\n"
            "Never insert test-only mock checks (such as `MagicMock` or `Mock`) into the solution.\n"
            "Format your response as:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n"
            "Brief one-sentence reason.\n"
            "```python\n<complete self-contained solution>\n```\n"
            f"{api_section}"
            f"{clue_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Test Suite:\n```python\n{_truncate_text(test_code, 2800)}\n```\n\n"
            f"Execution Error Output:\n```\n{_truncate_text(error_text, 2200)}\n```\n"
        )

    def _check_standalone(
        self,
        code: str,
        contract: _StarterContract,
        instruction_prompt: str,
    ) -> tuple[bool, str]:
        hard_errors = _check_static_integrity(code, contract, instruction_prompt)
        if hard_errors:
            return False, "IntegrityError:\n- " + "\n- ".join(hard_errors)
        return run_python_sandbox(_build_standalone_script(code), timeout_sec=10)

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="AdaptiveProbeVerifyHarness",
        )
        api_docs = self._get_selective_api_docs(row)
        contract = _extract_starter_contract(row.instruction_prompt)
        calls_used = 0

        # Call 1: Spec-faithful initial solution draft
        raw_draft = client.generate(
            self._draft_prompt(row.instruction_prompt, api_docs),
            usage=trace.usage,
        )
        calls_used += 1
        best_sol = _extract_code_safe(raw_draft)
        contract = _extract_starter_contract(row.instruction_prompt, best_sol)

        best_ok, standalone_err = self._check_standalone(
            best_sol, contract, row.instruction_prompt
        )
        if not best_ok:
            trace.error_history.append(f"[call1_standalone] {standalone_err[:500]}")
            if calls_used < self.MAX_CALLS:
                raw_fix = client.generate(
                    self._standalone_repair_prompt(
                        row.instruction_prompt, api_docs, best_sol, standalone_err
                    ),
                    usage=trace.usage,
                )
                calls_used += 1
                cand = _extract_code_safe(raw_fix)
                cand_ok, cand_err = self._check_standalone(
                    cand, contract, row.instruction_prompt
                )
                if cand_ok:
                    best_sol = cand
                    best_ok = True
                else:
                    trace.error_history.append(f"[call2_standalone] {cand_err[:500]}")
                    if _is_valid_python(cand) and not _is_valid_python(best_sol):
                        best_sol = cand

        # Call 2 (or 3): Blind independent specification test suite (T1)
        t1_code = ""
        if best_ok and calls_used < self.MAX_CALLS:
            raw_tests = client.generate(
                self._test_prompt(row.instruction_prompt, contract.func_name),
                usage=trace.usage,
            )
            calls_used += 1
            extracted_t1 = _extract_code_safe(raw_tests)
            t1_valid, cleaned_t1, t1_reason = _sanitize_and_validate_tests(
                extracted_t1, contract.func_name, min_assertions=2
            )
            if t1_valid:
                t1_code = cleaned_t1
            else:
                trace.error_history.append(f"[call{calls_used}_invalid_t1] {t1_reason}")

        # Execute T1 and branch adaptively
        if best_ok and t1_code:
            t1_passed, t1_err = run_python_sandbox(
                _build_test_script(best_sol, t1_code),
                timeout_sec=15,
            )

            if t1_passed:
                # Branch A/B: Draft passed T1. Inspect deterministic risk signals before stopping.
                probe_hints, starter_clues = _detect_risk_signals(
                    best_sol, contract, row.instruction_prompt, t1_code
                )
                # Only spend Call 3 on targeted probe tests if risk signals exist and room remains
                if probe_hints and calls_used + 1 < self.MAX_CALLS:
                    raw_probe = client.generate(
                        self._probe_test_prompt(
                            row.instruction_prompt, contract.func_name, probe_hints
                        ),
                        usage=trace.usage,
                    )
                    calls_used += 1
                    extracted_t2 = _extract_code_safe(raw_probe)
                    t2_valid, t2_code, t2_reason = _sanitize_and_validate_tests(
                        extracted_t2, contract.func_name, min_assertions=1
                    )
                    if not t2_valid:
                        trace.error_history.append(f"[call{calls_used}_invalid_t2] {t2_reason}")
                    else:
                        t2_passed, t2_err = run_python_sandbox(
                            _build_test_script(best_sol, t2_code),
                            timeout_sec=15,
                        )
                        if not t2_passed and calls_used < self.MAX_CALLS:
                            trace.error_history.append(f"[verify_probe] {t2_err[:600]}")
                            raw_repair = client.generate(
                                self._diagnostic_repair_prompt(
                                    row.instruction_prompt,
                                    api_docs,
                                    best_sol,
                                    t2_code,
                                    t2_err,
                                    starter_clues,
                                    is_probe_failure=True,
                                ),
                                usage=trace.usage,
                            )
                            calls_used += 1
                            verdict = _parse_verdict(raw_repair)
                            cand_sol = _extract_code_safe(raw_repair)
                            if (
                                verdict == "FIX_SOLUTION"
                                and cand_sol
                                and cand_sol.strip() != best_sol.strip()
                            ):
                                cand_ok, cand_err = self._check_standalone(
                                    cand_sol, contract, row.instruction_prompt
                                )
                                if not cand_ok:
                                    trace.error_history.append(
                                        f"[call{calls_used}_probe_standalone] {cand_err[:500]}"
                                    )
                                else:
                                    # Strict two-suite regression gate: must pass BOTH T1 and T2
                                    cand_t1_ok, cand_t1_err = run_python_sandbox(
                                        _build_test_script(cand_sol, t1_code),
                                        timeout_sec=15,
                                    )
                                    if not cand_t1_ok:
                                        trace.error_history.append(
                                            f"[call{calls_used}_probe_t1_regression] {cand_t1_err[:500]}"
                                        )
                                    else:
                                        cand_t2_ok, cand_t2_err = run_python_sandbox(
                                            _build_test_script(cand_sol, t2_code),
                                            timeout_sec=15,
                                        )
                                        if cand_t2_ok:
                                            best_sol = cand_sol
                                        else:
                                            trace.error_history.append(
                                                f"[call{calls_used}_probe_t2_fail] {cand_t2_err[:500]}"
                                            )
            else:
                # Branch C: Draft failed T1 -> regression-guarded diagnostic repair loop
                trace.error_history.append(f"[verify_initial] {t1_err[:600]}")
                best_score = _parse_test_score(t1_err)
                current_sol = best_sol
                current_err = t1_err

                while calls_used < self.MAX_CALLS:
                    _, starter_clues = _detect_risk_signals(
                        current_sol, contract, row.instruction_prompt, t1_code
                    )
                    raw_repair = client.generate(
                        self._diagnostic_repair_prompt(
                            row.instruction_prompt,
                            api_docs,
                            current_sol,
                            t1_code,
                            current_err,
                            starter_clues,
                            is_probe_failure=False,
                        ),
                        usage=trace.usage,
                    )
                    calls_used += 1
                    verdict = _parse_verdict(raw_repair)
                    cand_sol = _extract_code_safe(raw_repair)

                    if verdict == "TEST_BUG":
                        if not _is_valid_python(cand_sol) or cand_sol.strip() == best_sol.strip():
                            break

                    cand_ok, cand_standalone_err = self._check_standalone(
                        cand_sol, contract, row.instruction_prompt
                    )
                    if not cand_ok:
                        trace.error_history.append(
                            f"[call{calls_used}_standalone] {cand_standalone_err[:500]}"
                        )
                        current_sol = cand_sol if _is_valid_python(cand_sol) else best_sol
                        current_err = cand_standalone_err
                        continue

                    cand_passed, cand_err = run_python_sandbox(
                        _build_test_script(cand_sol, t1_code),
                        timeout_sec=15,
                    )
                    if cand_passed:
                        best_sol = cand_sol
                        break

                    trace.error_history.append(f"[call{calls_used}_test_fail] {cand_err[:600]}")
                    cand_score = _parse_test_score(cand_err)

                    if cand_score > best_score:
                        best_sol = cand_sol
                        best_score = cand_score

                    if verdict == "TEST_BUG":
                        break

                    current_sol = cand_sol
                    current_err = cand_err

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace