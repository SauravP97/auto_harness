import ast
import builtins
from dataclasses import dataclass, field
import re
import sys
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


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
                    _r_sys.stderr.write("TEST_SUMMARY: ran=0 failed=0 errors=1\nNo unittest methods executed.\n")
                    _r_sys.exit(1)
                if not _res.wasSuccessful():
                    _parts = []
                    for _t, _tb in (_res.failures + _res.errors)[:6]:
                        _parts.append(f"=== {_t} ===\n{_tb[-1200:]}")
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
                    _r_sys.stderr.write("TEST_SUMMARY: ran=0 failed=0 errors=1\nNo test functions found.\n")
                    _r_sys.exit(1)
                _failed_msgs = []
                for _n, _f in _fns:
                    try:
                        _f()
                    except Exception:
                        _failed_msgs.append(f"=== {_n} ===\n{_r_tb.format_exc()[-1200:]}")
                if _failed_msgs:
                    _r_sys.stderr.write("\n".join(_failed_msgs[:6]) + "\n")
                    _r_sys.stderr.write(f"TEST_SUMMARY: ran={len(_fns)} failed={len(_failed_msgs)} errors=0\n")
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


_BUILTIN_NAMES = set(dir(builtins)) | {
    "__name__",
    "__file__",
    "__doc__",
    "__package__",
    "__builtins__",
    "__spec__",
    "__annotations__",
    "__loader__",
}

_MOCK_ARTIFACT_NAMES = {"MagicMock", "Mock", "AsyncMock", "NonCallableMock"}


@dataclass
class _StarterContract:
    func_name: str = "task_func"
    pos_args: list[str] = field(default_factory=list)
    kwonly_args: list[str] = field(default_factory=list)
    has_vararg: bool = False
    has_kwarg: bool = False
    starter_imports: dict[str, str] = field(default_factory=dict)
    starter_constants: list[str] = field(default_factory=list)
    raw_starter: str = ""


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

    fence_matches = list(re.finditer(r"```(?:python)?\s*\n", region, flags=re.IGNORECASE))
    if not fence_matches:
        return ""

    start = fence_matches[-1].end()
    remainder = region[start:]
    close_match = re.search(r"\n`{2,3}\s*(?:\n|$)", remainder)
    block = remainder[:close_match.start()] if close_match else remainder
    return block.strip("\n")


def _extract_starter_contract(instruction_prompt: str, fallback_code: str = "") -> _StarterContract:
    contract = _StarterContract()
    raw_block = _extract_starter_block(instruction_prompt)
    contract.raw_starter = raw_block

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
            elif isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    continue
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
            contract.has_kwarg = fn.args.kwarg is not None
            return contract

    # Regex fallback for function name and imports if starter snippet is incomplete
    fn_matches = re.findall(
        r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(",
        instruction_prompt or "",
        flags=re.MULTILINE,
    )
    if fn_matches:
        contract.func_name = fn_matches[-1]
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

    if raw_block and not contract.starter_imports:
        for line in raw_block.splitlines():
            s = line.strip()
            if s.startswith(("import ", "from ")):
                try:
                    ltree = ast.parse(s)
                    for node in ltree.body:
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                bound = alias.asname or alias.name.split(".")[0]
                                contract.starter_imports[bound] = s
                        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                            for alias in node.names:
                                if alias.name != "*":
                                    bound = alias.asname or alias.name
                                    contract.starter_imports[bound] = s
                except SyntaxError:
                    continue

    return contract


def _collect_bound_names(node: ast.AST) -> set[str]:
    bound: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            bound.add(child.id)
        elif isinstance(child, ast.arg):
            bound.add(child.arg)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(child.name)
        elif isinstance(child, ast.Import):
            for alias in child.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(child, ast.ImportFrom):
            for alias in child.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(child, ast.ExceptHandler) and child.name:
            bound.add(child.name)
        elif isinstance(child, ast.Global):
            bound.update(child.names)
        elif isinstance(child, ast.Nonlocal):
            bound.update(child.names)
    return bound


def _collect_load_names_skip_annotations(node: ast.AST) -> set[str]:
    loads: set[str] = set()

    def _visit(n: ast.AST) -> None:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            return
        if isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Load):
                loads.add(n.id)
            return
        if isinstance(n, ast.arg):
            return
        if isinstance(n, ast.AnnAssign):
            if n.value is not None:
                _visit(n.value)
            if not isinstance(n.target, ast.Name):
                _visit(n.target)
            return
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in n.decorator_list:
                _visit(dec)
            for d in n.args.defaults:
                _visit(d)
            for d in n.args.kw_defaults:
                if d is not None:
                    _visit(d)
            for stmt in n.body:
                _visit(stmt)
            return
        for child in ast.iter_child_nodes(n):
            _visit(child)

    _visit(node)
    return loads


def _find_undefined_names(tree: ast.Module) -> list[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            return []

    # Collect all bound names at module scope plus all local bindings inside functions/classes
    module_bound = set(_BUILTIN_NAMES)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            module_bound.add(node.name)
        else:
            module_bound.update(_collect_bound_names(node))

    undefined: set[str] = set()

    def _check_scope(scope_node: ast.AST, visible: set[str]) -> None:
        local_bound = set(visible) | _collect_bound_names(scope_node)
        if isinstance(scope_node, ast.Module):
            for stmt in scope_node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    _check_scope(stmt, local_bound)
                else:
                    for name in _collect_load_names_skip_annotations(stmt):
                        if name not in local_bound:
                            undefined.add(name)
        else:
            for name in _collect_load_names_skip_annotations(scope_node):
                if name not in local_bound:
                    undefined.add(name)

    _check_scope(tree, module_bound)
    return sorted(undefined)


def _analyze_solution_static(
    code: str,
    contract: _StarterContract,
    instruction_prompt: str,
) -> tuple[list[str], list[str]]:
    """Run deterministic AST contract and quality checks on a candidate solution.

    Returns (hard_errors, contract_warnings).
    """
    hard_errors: list[str] = []
    warnings: list[str] = []

    if not code or not code.strip():
        return ["Empty solution code."], []

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"], []

    # 1. Target function presence and signature compatibility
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
        hard_errors.append(f"Missing expected top-level function '{contract.func_name}'.")
    elif contract.pos_args or contract.kwonly_args:
        sol_pos = [a.arg for a in (target_fn.args.posonlyargs + target_fn.args.args)]
        sol_kwonly = [a.arg for a in target_fn.args.kwonlyargs]
        sol_has_kwarg = target_fn.args.kwarg is not None
        sol_required_pos = len(sol_pos) - len(target_fn.args.defaults)
        if not contract.has_vararg and sol_required_pos > len(contract.pos_args):
            hard_errors.append(
                f"Function '{contract.func_name}' requires {sol_required_pos} positional "
                f"arguments, but starter signature has {len(contract.pos_args)} ({contract.pos_args})."
            )
        if not sol_has_kwarg:
            expected_named = set(contract.pos_args + contract.kwonly_args)
            actual_named = set(sol_pos + sol_kwonly)
            missing_params = [p for p in (contract.pos_args + contract.kwonly_args) if p not in actual_named]
            if missing_params and expected_named:
                hard_errors.append(
                    f"Function '{contract.func_name}' is missing starter parameter(s): {', '.join(missing_params)}."
                )

    # 2. Starter constants preservation
    for const_name in contract.starter_constants:
        if const_name not in top_defined:
            hard_errors.append(f"Missing starter constant/object '{const_name}'.")

    # 3. Test-mock leakage detection
    prompt_text = instruction_prompt or ""
    leaked_mocks: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _MOCK_ARTIFACT_NAMES:
            if node.id not in prompt_text:
                leaked_mocks.add(node.id)
    if leaked_mocks:
        hard_errors.append(
            f"Solution references test/mock artifact(s) not in specification: {', '.join(sorted(leaked_mocks))}."
        )

    # 4. Undefined name detection
    undef = _find_undefined_names(tree)
    if undef:
        hard_errors.append(f"Potentially undefined symbol(s): {', '.join(undef[:8])}.")

    # 5. Soft contract warnings: unused starter imports & constants
    all_load_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                all_load_names.add(sub.id)

    for sym, import_stmt in contract.starter_imports.items():
        if sym not in all_load_names:
            warnings.append(f"Unused starter import `{sym}` (from `{import_stmt}`).")

    fn_load_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    fn_load_names.add(sub.id)

    for const_name in contract.starter_constants:
        if const_name in top_defined and const_name not in fn_load_names:
            warnings.append(f"Unused starter constant/object `{const_name}`.")

    return hard_errors, warnings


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
        return False, "", f"Tests do not reference target function '{func_name}'"
    if test_count < 1:
        return False, "", "No test methods or test_* functions found"
    if assertion_count < 2:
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


def _parse_failure_count(error_text: str) -> tuple[bool, int, int]:
    matches = re.findall(
        r"TEST_SUMMARY:\s*ran=(\d+)\s+failed=(\d+)\s+errors=(\d+)",
        error_text or "",
    )
    if matches:
        ran, failed, errors = (int(x) for x in matches[-1])
        if ran > 0:
            bad = failed + errors
            return True, bad, max(0, ran - bad)
    return False, 999999, 0


def _is_strictly_better(
    cand_fc: tuple[bool, int, int],
    best_fc: tuple[bool, int, int] | None,
) -> bool:
    if best_fc is None:
        return cand_fc[0]
    if cand_fc[0] and not best_fc[0]:
        return True
    if cand_fc[0] and best_fc[0]:
        if cand_fc[1] < best_fc[1]:
            return True
        if cand_fc[1] == best_fc[1] and cand_fc[2] > best_fc[2]:
            return True
    return False


def _parse_verdict(raw_text: str, valid_verdicts: tuple[str, ...], default: str) -> str:
    for line in (raw_text or "").splitlines()[:12]:
        cleaned = line.replace("*", "").replace("#", "").strip().upper()
        if "VERDICT:" in cleaned:
            for v in valid_verdicts:
                if v in cleaned:
                    return v
    return default


class StaticVerifiedRepairHarness(AgenticHarness):
    """Spec-grounded drafting with AST static contract analysis, independent testing, and regression-aware repair."""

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
            "1. Keep the exact starter imports, constants, and function signature. Account for why every "
            "starter import and constant is provided—it is a strong cue to expected input types, parsing, "
            "or intended implementation.\n"
            "2. Satisfy every explicit requirement in the prompt: return types, exact column/key/title/label names, "
            "filtering rules, specified exceptions, and any doctest examples.\n"
            "3. Handle edge cases cleanly (e.g., empty inputs, alternative input formats implied by the prompt) "
            "without adding unrequested transformations (such as unrequested rounding) or undocumented status/attribute "
            "checks on external or mocked objects.\n"
            "4. Use only APIs compatible with the installed library versions.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}\n"
            f"Task:\n{instruction_prompt}\n"
        )

    def _static_audit_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        warnings: list[str],
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        warning_lines = "\n".join(f"- {w}" for w in warnings)
        return (
            "Static analysis of your candidate solution flagged unused symbol(s) from the task's starter code:\n"
            f"{warning_lines}\n\n"
            "Carefully re-read the task specification and starter signature word-for-word to check whether any "
            "unused starter import or constant reveals a misunderstood input type, parsing method, or required "
            "behavior (for example: scalar vs sequence arguments, random generation vs passed data, specific "
            "parsing/formatting library, or string vs structured inputs).\n"
            "Decision rule (be conservative to preserve already-correct solutions):\n"
            "- If the unused starter symbol(s) reveal a genuine misunderstanding or missed requirement, start with "
            "`VERDICT: FIX_SOLUTION` and provide the complete corrected solution.\n"
            "- If the current solution is already completely faithful to the specification and the unused starter "
            "symbol(s) are genuinely unnecessary, start with `VERDICT: KEEP_SOLUTION` and do NOT artificially force "
            "dummy usage.\n"
            "Format:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: KEEP_SOLUTION)\n"
            "Brief one-sentence reason.\n"
            "```python\n<complete solution if FIX_SOLUTION>\n```\n"
            f"{api_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n"
        )

    def _test_prompt(self, instruction_prompt: str, func_name: str) -> str:
        return (
            f"Write a concise `unittest.TestCase` test suite to independently verify `{func_name}` "
            "against ONLY the problem specification and starter code below.\n"
            "Requirements for the test suite:\n"
            "1. Write 3 to 5 focused `test_*` methods covering:\n"
            "   - Basic normal inputs (include any doctest example from the prompt if given, and infer input types "
            "carefully from the starter imports, constants, and parameter signature).\n"
            "   - Explicit return types, shapes/lengths, exact required names/labels/values.\n"
            "   - Specified edge cases (e.g., empty inputs) and explicitly specified exceptions.\n"
            f"2. Assume `{func_name}` is already defined in the global namespace. Do NOT redefine or import `{func_name}`.\n"
            "3. Do NOT call `unittest.main()` or `sys.exit()`.\n"
            "4. Do NOT make real network requests; mock network/external calls with `unittest.mock.patch` "
            "and use `tempfile.TemporaryDirectory()` for any filesystem tests.\n"
            "5. Test ONLY requirements explicitly stated or directly implied by the specification and starter code. "
            "Do NOT assert undocumented exact error message strings, undocumented plot styles/titles, "
            "or unseeded random outputs.\n"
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
            "The Python solution below failed static contract checks or failed to import/compile in the execution environment.\n"
            "Fix all reported errors while strictly satisfying the task specification and starter signature.\n"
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
        static_warnings: list[str],
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        warning_section = ""
        if static_warnings:
            warning_section = (
                "\nStatic Analysis Notes on Current Solution:\n"
                + "\n".join(f"- {w}" for w in static_warnings)
                + "\n"
            )
        return (
            "An independently generated test suite failed when run against the current Python solution.\n"
            "Treat the test suite as potentially flawed. Carefully re-read the task specification word-for-word "
            "and inspect the traceback to determine the root cause:\n"
            "- If the solution has a genuine bug, crash, API mismatch, unhandled edge case, missed specification "
            "requirement, or overly rigid unrequested check that fails on simple mocked/minimal objects, start with "
            "`VERDICT: FIX_SOLUTION` and provide the complete corrected solution.\n"
            "- If the solution is already faithful to the specification and the failure is caused solely by a bug or "
            "undocumented assumption in the test suite, start with `VERDICT: TEST_BUG` and return the original "
            "solution unchanged.\n"
            "Important: Never insert test-only artifacts (such as `MagicMock` or `Mock` checks) into the solution.\n"
            "Format your response as:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n"
            "Brief one-sentence reason.\n"
            "```python\n<complete self-contained solution>\n```\n"
            f"{api_section}"
            f"{warning_section}\n"
            f"Task Specification:\n{instruction_prompt}\n\n"
            f"Current Solution:\n```python\n{solution_code}\n```\n\n"
            f"Independent Test Suite:\n```python\n{_truncate_text(test_code, 2800)}\n```\n\n"
            f"Execution Error Output:\n```\n{_truncate_text(error_text, 2200)}\n```\n"
        )

    def _check_static_and_standalone(
        self,
        code: str,
        contract: _StarterContract,
        instruction_prompt: str,
    ) -> tuple[bool, str, list[str]]:
        hard_errors, warnings = _analyze_solution_static(code, contract, instruction_prompt)
        if hard_errors:
            return False, "StaticCheckError:\n- " + "\n- ".join(hard_errors), warnings
        script = _build_standalone_script(code)
        ok, err = run_python_sandbox(script, timeout_sec=10)
        return ok, err, warnings

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="StaticVerifiedRepairHarness",
        )
        api_docs = self._get_selective_api_docs(row)
        contract = _extract_starter_contract(row.instruction_prompt)
        calls_used = 0

        # Call 1: Spec-grounded initial solution draft
        raw_draft = client.generate(
            self._draft_prompt(row.instruction_prompt, api_docs),
            usage=trace.usage,
        )
        calls_used += 1
        best_sol = extract_python_code(raw_draft)
        contract = _extract_starter_contract(row.instruction_prompt, best_sol)

        best_ok, standalone_err, static_warnings = self._check_static_and_standalone(
            best_sol, contract, row.instruction_prompt
        )
        if not best_ok:
            trace.error_history.append(f"[call1_static_standalone] {standalone_err[:500]}")
            if calls_used < self.MAX_CALLS:
                raw_fix = client.generate(
                    self._standalone_repair_prompt(
                        row.instruction_prompt, api_docs, best_sol, standalone_err
                    ),
                    usage=trace.usage,
                )
                calls_used += 1
                cand = extract_python_code(raw_fix)
                cand_ok, cand_err, cand_warnings = self._check_static_and_standalone(
                    cand, contract, row.instruction_prompt
                )
                if cand_ok:
                    best_sol = cand
                    best_ok = True
                    static_warnings = cand_warnings
                else:
                    trace.error_history.append(f"[call2_static_standalone] {cand_err[:500]}")
                    if _is_valid_python(cand) and not _is_valid_python(best_sol):
                        best_sol = cand

        # Targeted Static-Contract Audit when starter imports/constants were left unused
        if best_ok and static_warnings and calls_used == 1:
            raw_audit = client.generate(
                self._static_audit_prompt(
                    row.instruction_prompt, api_docs, best_sol, static_warnings
                ),
                usage=trace.usage,
            )
            calls_used += 1
            audit_verdict = _parse_verdict(
                raw_audit, ("KEEP_SOLUTION", "FIX_SOLUTION"), default="KEEP_SOLUTION"
            )
            if audit_verdict == "FIX_SOLUTION":
                cand_audit = extract_python_code(raw_audit)
                if cand_audit and cand_audit.strip() != best_sol.strip():
                    cand_ok, cand_err, cand_warnings = self._check_static_and_standalone(
                        cand_audit, contract, row.instruction_prompt
                    )
                    if cand_ok:
                        best_sol = cand_audit
                        static_warnings = cand_warnings
                    else:
                        trace.error_history.append(
                            f"[call{calls_used}_audit_rejected] {cand_err[:500]}"
                        )

        # Generate independent specification tests (without showing the solution)
        test_code = ""
        if best_ok and calls_used < self.MAX_CALLS:
            raw_tests = client.generate(
                self._test_prompt(row.instruction_prompt, contract.func_name),
                usage=trace.usage,
            )
            calls_used += 1
            extracted_tests = extract_python_code(raw_tests)
            tests_valid, cleaned_tests, test_reason = _sanitize_and_validate_tests(
                extracted_tests, contract.func_name
            )
            if tests_valid:
                test_code = cleaned_tests
            else:
                trace.error_history.append(f"[call{calls_used}_invalid_tests] {test_reason}")

        # Verify solution against independent tests and perform regression-aware repair if needed
        if best_ok and test_code:
            test_script = _build_test_script(best_sol, test_code)
            passed, err = run_python_sandbox(test_script, timeout_sec=15)

            if not passed:
                trace.error_history.append(f"[verify_initial] {err[:600]}")
                best_fail_count = _parse_failure_count(err)
                current_sol = best_sol
                current_err = err
                current_warnings = static_warnings

                while calls_used < self.MAX_CALLS:
                    raw_repair = client.generate(
                        self._diagnostic_repair_prompt(
                            row.instruction_prompt,
                            api_docs,
                            current_sol,
                            test_code,
                            current_err,
                            current_warnings,
                        ),
                        usage=trace.usage,
                    )
                    calls_used += 1
                    verdict = _parse_verdict(
                        raw_repair, ("TEST_BUG", "FIX_SOLUTION"), default="FIX_SOLUTION"
                    )
                    cand_sol = extract_python_code(raw_repair)

                    if verdict == "TEST_BUG":
                        if not _is_valid_python(cand_sol) or cand_sol.strip() == best_sol.strip():
                            break

                    cand_ok, cand_static_err, cand_warnings = self._check_static_and_standalone(
                        cand_sol, contract, row.instruction_prompt
                    )
                    if not cand_ok:
                        trace.error_history.append(
                            f"[call{calls_used}_static_standalone] {cand_static_err[:500]}"
                        )
                        current_sol = cand_sol if _is_valid_python(cand_sol) else best_sol
                        current_err = cand_static_err
                        current_warnings = cand_warnings
                        continue

                    cand_passed, cand_err = run_python_sandbox(
                        _build_test_script(cand_sol, test_code),
                        timeout_sec=15,
                    )
                    if cand_passed:
                        best_sol = cand_sol
                        break

                    trace.error_history.append(f"[call{calls_used}_test_fail] {cand_err[:600]}")
                    cand_fail_count = _parse_failure_count(cand_err)

                    if _is_strictly_better(cand_fail_count, best_fail_count):
                        best_sol = cand_sol
                        best_fail_count = cand_fail_count

                    if verdict == "TEST_BUG":
                        break

                    current_sol = cand_sol
                    current_err = cand_err
                    current_warnings = cand_warnings

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace