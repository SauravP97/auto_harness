import ast
import builtins
from dataclasses import dataclass, field
import re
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
_CLEANUP_CALL_ATTRS = {"close", "remove", "unlink", "rmdir", "rmtree", "terminate", "kill"}


@dataclass
class _StarterContract:
    func_name: str = "task_func"
    signature_header: str = ""
    pos_args: list[str] = field(default_factory=list)
    kwonly_args: list[str] = field(default_factory=list)
    has_vararg: bool = False
    has_kwarg: bool = False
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


def _extract_fenced_blocks(raw_text: str) -> list[str]:
    matches = re.findall(
        r"```(?:python|py)?\s*\n(.*?)```",
        raw_text or "",
        flags=re.DOTALL | re.IGNORECASE,
    )
    return [m.strip("\n") for m in matches if m and m.strip()]


def _extract_solution_code(raw_text: str, func_name: str) -> str:
    blocks = _extract_fenced_blocks(raw_text)
    if len(blocks) <= 1:
        return extract_python_code(raw_text)

    valid_blocks: list[tuple[str, ast.Module]] = []
    for block in blocks:
        try:
            tree = ast.parse(block)
            valid_blocks.append((block, tree))
        except SyntaxError:
            continue

    for block, tree in reversed(valid_blocks):
        if any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func_name
            for n in tree.body
        ):
            return block

    if valid_blocks:
        return valid_blocks[-1][0]
    return extract_python_code(raw_text)


def _extract_test_code(raw_text: str) -> str:
    blocks = _extract_fenced_blocks(raw_text)
    if len(blocks) <= 1:
        return extract_python_code(raw_text)

    valid_blocks: list[tuple[str, ast.Module]] = []
    for block in blocks:
        try:
            tree = ast.parse(block)
            valid_blocks.append((block, tree))
        except SyntaxError:
            continue

    for block, tree in reversed(valid_blocks):
        has_test = any(
            (isinstance(n, ast.ClassDef) and any("TestCase" in ast.unparse(b) for b in n.bases))
            or (isinstance(n, ast.FunctionDef) and n.name.startswith("test_"))
            for n in tree.body
        )
        if has_test:
            return block

    if valid_blocks:
        return valid_blocks[-1][0]
    return extract_python_code(raw_text)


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


def _format_signature_header(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        stub_cls = ast.AsyncFunctionDef if isinstance(fn, ast.AsyncFunctionDef) else ast.FunctionDef
        stub = stub_cls(
            name=fn.name,
            args=fn.args,
            body=[ast.Pass()],
            decorator_list=[],
            returns=fn.returns,
        )
        ast.fix_missing_locations(stub)
        header = ast.unparse(stub).splitlines()[0].rstrip(":").strip()
        return header
    except Exception:
        all_params = [a.arg for a in (fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs)]
        return f"def {fn.name}({', '.join(all_params)})"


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
            contract.signature_header = _format_signature_header(fn)
            contract.pos_args = [a.arg for a in (fn.args.posonlyargs + fn.args.args)]
            contract.kwonly_args = [a.arg for a in fn.args.kwonlyargs]
            contract.has_vararg = fn.args.vararg is not None
            contract.has_kwarg = fn.args.kwarg is not None
            return contract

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
                n
                for n in ftree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            chosen = next((f for f in funcs if f.name == "task_func"), funcs[-1] if funcs else None)
            if chosen is not None:
                contract.func_name = chosen.name
                contract.signature_header = _format_signature_header(chosen)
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


def _format_starter_contract_checklist(contract: _StarterContract) -> str:
    lines: list[str] = []
    if contract.signature_header:
        lines.append(f"- Function signature: `{contract.signature_header}`")
    else:
        lines.append(f"- Target function: `{contract.func_name}`")
    if contract.starter_imports:
        import_items = [f"`{sym}` (`{stmt}`)" for sym, stmt in contract.starter_imports.items()]
        lines.append("- Starter imports: " + ", ".join(import_items))
    if contract.starter_constants:
        const_items = [f"`{c}`" for c in contract.starter_constants]
        lines.append("- Starter constants: " + ", ".join(const_items))
    return "\n".join(lines)


def _collect_bound_names(node: ast.AST) -> set[str]:
    bound: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            bound.add(child.id)
        elif isinstance(child, ast.arg):
            bound.add(child.arg)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(child.name)
            for tp in getattr(child, "type_params", ()):
                tp_name = getattr(tp, "name", None)
                if tp_name:
                    bound.add(tp_name)
        elif isinstance(child, ast.Import):
            for alias in child.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(child, ast.ImportFrom):
            for alias in child.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(child, ast.ExceptHandler) and child.name:
            bound.add(child.name)
        elif isinstance(child, (ast.Global, ast.Nonlocal)):
            bound.update(child.names)
        elif hasattr(ast, "MatchAs") and isinstance(child, ast.MatchAs) and child.name:
            bound.add(child.name)
        elif hasattr(ast, "MatchStar") and isinstance(child, ast.MatchStar) and child.name:
            bound.add(child.name)
        elif hasattr(ast, "MatchMapping") and isinstance(child, ast.MatchMapping) and child.rest:
            bound.add(child.rest)
    return bound


def _collect_load_names_skip_annotations(node: ast.AST) -> set[str]:
    loads: set[str] = set()

    def _visit(n: ast.AST) -> None:
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.arg)):
            return
        if isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Load):
                loads.add(n.id)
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


def _find_unused_parameters(target_fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    params = [
        a.arg
        for a in (target_fn.args.posonlyargs + target_fn.args.args + target_fn.args.kwonlyargs)
        if a.arg not in ("self", "cls") and not a.arg.startswith("_")
    ]
    if not params:
        return []

    body_loads: set[str] = set()
    calls_locals = False
    for stmt in target_fn.body:
        body_loads.update(_collect_load_names_skip_annotations(stmt))
        for sub in ast.walk(stmt):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id in ("locals", "vars")
            ):
                calls_locals = True

    if calls_locals:
        return []

    return [p for p in params if p not in body_loads]


def _find_broad_silent_excepts(target_fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Detect bare `except:` or `except Exception:` blocks without re-raising (diagnostic clue only)."""
    clues: list[str] = []
    for node in ast.walk(target_fn):
        if not isinstance(node, ast.Try):
            continue
        if len(node.body) == 1 and isinstance(node.body[0], ast.Expr):
            call = node.body[0].value
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr in _CLEANUP_CALL_ATTRS
            ):
                continue
        for handler in node.handlers:
            is_broad = handler.type is None or (
                isinstance(handler.type, ast.Name)
                and handler.type.id in ("Exception", "BaseException")
            ) or (
                isinstance(handler.type, ast.Tuple)
                and any(
                    isinstance(elt, ast.Name) and elt.id in ("Exception", "BaseException")
                    for elt in handler.type.elts
                )
            )
            if is_broad and not any(isinstance(sub, ast.Raise) for sub in ast.walk(handler)):
                clues.append(
                    f"Line {handler.lineno}: broad `except` silently suppresses errors without re-raising "
                    "(check if it hides a real runtime error or wrong fallback)."
                )
    return clues


def _analyze_solution_static(
    code: str,
    contract: _StarterContract,
    instruction_prompt: str,
) -> tuple[list[str], list[str], list[str]]:
    """Run deterministic AST contract checks on a candidate solution.

    Returns (hard_errors, unused_params, diagnostic_clues).
    """
    hard_errors: list[str] = []
    unused_params: list[str] = []
    diagnostic_clues: list[str] = []

    if not code or not code.strip():
        return ["Empty solution code."], [], []

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"], [], []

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
    else:
        if contract.pos_args or contract.kwonly_args:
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
                actual_named = set(sol_pos + sol_kwonly)
                missing_params = [
                    p for p in (contract.pos_args + contract.kwonly_args) if p not in actual_named
                ]
                if missing_params:
                    hard_errors.append(
                        f"Function '{contract.func_name}' is missing starter parameter(s): "
                        f"{', '.join(missing_params)}."
                    )

        unused_params = _find_unused_parameters(target_fn)
        diagnostic_clues.extend(_find_broad_silent_excepts(target_fn))

    for const_name in contract.starter_constants:
        if const_name not in top_defined:
            hard_errors.append(f"Missing starter constant/object '{const_name}'.")

    prompt_text = instruction_prompt or ""
    leaked_mocks: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _MOCK_ARTIFACT_NAMES:
            if node.id not in prompt_text:
                leaked_mocks.add(node.id)
    if leaked_mocks:
        hard_errors.append(
            f"Solution references test/mock artifact(s) not in specification: "
            f"{', '.join(sorted(leaked_mocks))}."
        )

    undef = _find_undefined_names(tree)
    if undef:
        hard_errors.append(f"Potentially undefined symbol(s): {', '.join(undef[:8])}.")

    all_loads: set[str] = set()
    fn_loads: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                all_loads.add(sub.id)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    fn_loads.add(sub.id)

    for sym, stmt in contract.starter_imports.items():
        if sym not in all_loads:
            diagnostic_clues.append(f"Unused starter import `{sym}` (from `{stmt}`).")
    for const_name in contract.starter_constants:
        if const_name in top_defined and const_name not in fn_loads:
            diagnostic_clues.append(f"Unused starter constant `{const_name}`.")

    return hard_errors, unused_params, diagnostic_clues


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
    lines = [line.strip() for line in (raw_text or "").splitlines() if line.strip()]
    for line in lines[:12]:
        cleaned = line.replace("*", "").replace("#", "").strip()
        match = re.search(
            r"VERDICT\s*:\s*(TEST_BUG|FIX_SOLUTION)\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).upper()
    return "FIX_SOLUTION"


class StarterContractDecomposeHarness(AgenticHarness):
    """Pre-code starter-contract decomposition with blind verification and regression-guarded diagnostic repair."""

    MAX_CALLS = 4

    def _get_api_docs(self, row: DataSetRow) -> str:
        libs = parse_libs_field(row.libs)
        if not libs:
            return ""
        try:
            docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
            return _truncate_text(docs, 2200) if docs else ""
        except Exception:
            return ""

    def _draft_prompt(
        self,
        instruction_prompt: str,
        contract: _StarterContract,
        api_docs: str,
    ) -> str:
        checklist = _format_starter_contract_checklist(contract)
        api_section = ""
        if api_docs:
            api_section = (
                "\nInstalled library API reference (match signatures compatible with this environment):\n"
                f"{api_docs}\n"
            )
        return (
            "Solve the Python programming task below.\n"
            "First, write a brief plain-text `CONTRACT ANALYSIS` (4 to 6 short bullets, NO fenced code blocks) "
            "before writing any code:\n"
            "1. Starter Symbols: Explain the intended role of EVERY starter import and constant listed below. "
            "If your initial guess of an input type would leave a starter import or constant unused, reconsider "
            "what input type and behavior the specification actually implies.\n"
            "2. Parameters & Valid Input Formats: For every parameter in the starter signature, state its exact role "
            "and any plausible valid input formats not rigidly fixed by the spec (e.g., scalar vs sequence, integer "
            "bound vs collection, non-ISO date/time strings, `file://` URI vs local path vs HTTP URL, string/delimited "
            "data vs DataFrame, empty or single-item edge cases).\n"
            "3. Exact Output & Exception Contract: State the exact return type, tuple order, column/key/title/label "
            "names, computation rules, and ONLY the exceptions explicitly required by the spec.\n"
            "4. Minimal External Interfaces & Error Transparency: Use the simplest direct API calls compatible with "
            "the installed libraries; avoid unrequested checks or wrappers on external/returned objects (such as "
            "undocumented status/method checks or unnecessary request/context-manager layers) that break minimal "
            "fakes or valid callers; never use broad `except Exception` blocks to silently swallow errors or re-wrap "
            "unrelated exceptions unless explicitly required.\n\n"
            "After the brief `CONTRACT ANALYSIS`, output ONLY ONE complete, self-contained ```python ... ``` code "
            "block keeping the exact starter imports, constants, and function signature.\n\n"
            f"Detected Starter Contract:\n{checklist}\n"
            f"{api_section}\n"
            f"Task:\n{instruction_prompt}\n"
        )

    def _test_prompt(self, instruction_prompt: str, contract: _StarterContract) -> str:
        checklist = _format_starter_contract_checklist(contract)
        func_name = contract.func_name
        return (
            f"Write an independent `unittest.TestCase` test suite to verify `{func_name}` against ONLY the task "
            "specification and starter contract below.\n"
            "First, write a brief 3-bullet plain-text `TEST PLAN` (NO fenced code blocks) confirming:\n"
            "1. How your test inputs align with EVERY starter parameter, starter import, and starter constant.\n"
            "2. Which explicit return types, names/labels/values, boundary cases, valid input format variations, "
            "and explicitly specified exceptions you will test.\n"
            "3. For any external/network calls, what minimal mock/fake object provides ONLY the attributes directly "
            "implied by the specification.\n\n"
            "Then output ONLY ONE ```python ... ``` code block containing 4 to 5 focused `test_*` methods:\n"
            f"- Assume `{func_name}` is already defined in globals. Do NOT redefine or import `{func_name}`.\n"
            "- Do NOT call `unittest.main()` or `sys.exit()`.\n"
            "- Never make real network requests; use `unittest.mock.patch` for external calls and "
            "`tempfile.TemporaryDirectory()` for files; keep tests fast.\n"
            "- Assert ONLY requirements explicitly stated or directly implied by the specification and starter code. "
            "Do NOT assert undocumented exact error message wording, undocumented plot styling, or unseeded random values.\n\n"
            f"Detected Starter Contract:\n{checklist}\n\n"
            f"Task Specification:\n{instruction_prompt}\n"
        )

    def _contract_repair_prompt(
        self,
        instruction_prompt: str,
        api_docs: str,
        solution_code: str,
        error_text: str,
        diagnostic_clues: list[str],
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        clue_section = ""
        if diagnostic_clues:
            clue_section = (
                "\nAdditional Starter/Static Clues:\n"
                + "\n".join(f"- {c}" for c in diagnostic_clues)
                + "\n"
            )
        return (
            "The Python solution below failed static contract verification or standalone execution.\n"
            "Carefully re-read the task specification and starter signature, fix every reported defect, and ensure "
            "each parameter, starter import, and requirement is handled faithfully.\n"
            "Return ONLY one complete ```python ... ``` code block.\n"
            f"{api_section}"
            f"{clue_section}\n"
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
        diagnostic_clues: list[str],
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        clue_section = ""
        if diagnostic_clues:
            clue_section = (
                "\nStatic Diagnostic Clues (inspect carefully—these often explain misunderstood contracts "
                "or hidden runtime exceptions):\n"
                + "\n".join(f"- {c}" for c in diagnostic_clues)
                + "\n"
            )
        return (
            "An independently generated test suite failed when run against the current Python solution.\n"
            "Treat the test suite as potentially flawed. Carefully re-read the task specification word-for-word, "
            "check every starter import/constant/parameter, and trace the failure:\n"
            "- If the solution has a genuine bug, crash, API version mismatch, misunderstood input type, unhandled "
            "edge case or valid input format, silently swallowed error, unrequested transformation, or overly rigid "
            "check on external/mocked objects, start with `VERDICT: FIX_SOLUTION` and provide the complete corrected solution.\n"
            "- If the solution is already faithful to the specification and the failure is caused solely by a bug or "
            "undocumented assumption in the test suite, start with `VERDICT: TEST_BUG` and return the original solution unchanged.\n"
            "Never insert test-only mock checks (such as `MagicMock` or `Mock`) into the solution.\n"
            "Format your response as:\n"
            "VERDICT: FIX_SOLUTION  (or VERDICT: TEST_BUG)\n"
            "DIAGNOSIS: 2-4 concise plain-text lines (NO fenced code blocks) tracing the root cause.\n"
            "```python\n<complete self-contained solution>\n```\n"
            f"{api_section}"
            f"{clue_section}\n"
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
        enforce_param_usage: bool = False,
    ) -> tuple[bool, str, list[str], list[str]]:
        hard_errors, unused_params, diagnostic_clues = _analyze_solution_static(
            code, contract, instruction_prompt
        )
        errors = list(hard_errors)
        if enforce_param_usage and unused_params:
            errors.append(
                f"Parameter(s) declared in '{contract.func_name}' are never used in the function body: "
                f"{', '.join(unused_params)}. Re-read the specification to ensure their role is implemented."
            )
        if errors:
            return False, "StaticCheckError:\n- " + "\n- ".join(errors), unused_params, diagnostic_clues

        ok, err = run_python_sandbox(_build_standalone_script(code), timeout_sec=10)
        return ok, err, unused_params, diagnostic_clues

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="StarterContractDecomposeHarness",
        )
        api_docs = self._get_api_docs(row)
        contract = _extract_starter_contract(row.instruction_prompt)
        calls_used = 0

        # Call 1: Pre-code starter-contract decomposition + API-informed initial draft
        raw_draft = client.generate(
            self._draft_prompt(row.instruction_prompt, contract, api_docs),
            usage=trace.usage,
        )
        calls_used += 1
        best_sol = _extract_solution_code(raw_draft, contract.func_name)
        contract = _extract_starter_contract(row.instruction_prompt, best_sol)

        # High-precision static contract + standalone gate (including unused parameter detection)
        best_ok, static_err, unused_params, diagnostic_clues = self._check_static_and_standalone(
            best_sol, contract, row.instruction_prompt, enforce_param_usage=True
        )
        if not best_ok:
            trace.error_history.append(f"[call1_contract_standalone] {static_err[:500]}")
            if calls_used < self.MAX_CALLS:
                raw_fix = client.generate(
                    self._contract_repair_prompt(
                        row.instruction_prompt,
                        api_docs,
                        best_sol,
                        static_err,
                        diagnostic_clues,
                    ),
                    usage=trace.usage,
                )
                calls_used += 1
                if raw_fix:
                    cand = _extract_solution_code(raw_fix, contract.func_name)
                    cand_ok, cand_err, cand_unused, cand_clues = self._check_static_and_standalone(
                        cand, contract, row.instruction_prompt, enforce_param_usage=False
                    )
                    if cand_ok:
                        prev_hard_ok, _, _, _ = self._check_static_and_standalone(
                            best_sol, contract, row.instruction_prompt, enforce_param_usage=False
                        )
                        if (not prev_hard_ok) or (len(cand_unused) < len(unused_params)):
                            best_sol = cand
                            unused_params = cand_unused
                            diagnostic_clues = cand_clues
                        best_ok = True
                    else:
                        trace.error_history.append(f"[call2_contract_standalone] {cand_err[:500]}")
                        prev_hard_ok, _, _, _ = self._check_static_and_standalone(
                            best_sol, contract, row.instruction_prompt, enforce_param_usage=False
                        )
                        if prev_hard_ok:
                            best_ok = True
                        elif _is_valid_python(cand) and not _is_valid_python(best_sol):
                            best_sol = cand
                            diagnostic_clues = cand_clues

        # Call 2 (or 3): Blind contract-grounded specification test generation
        test_code = ""
        if best_ok and calls_used < self.MAX_CALLS:
            raw_tests = client.generate(
                self._test_prompt(row.instruction_prompt, contract),
                usage=trace.usage,
            )
            calls_used += 1
            if raw_tests:
                extracted_tests = _extract_test_code(raw_tests)
                tests_valid, cleaned_tests, test_reason = _sanitize_and_validate_tests(
                    extracted_tests, contract.func_name
                )
                if tests_valid:
                    test_code = cleaned_tests
                else:
                    trace.error_history.append(f"[call{calls_used}_invalid_tests] {test_reason}")

        # Verify solution against blind tests; preserve passing solutions untouched, repair only on failure
        if best_ok and test_code:
            passed, err = run_python_sandbox(
                _build_test_script(best_sol, test_code),
                timeout_sec=15,
            )

            if not passed:
                trace.error_history.append(f"[verify_initial] {err[:600]}")
                best_score = _parse_test_score(err)
                current_sol = best_sol
                current_err = err
                current_clues = list(diagnostic_clues)
                if unused_params:
                    current_clues.insert(
                        0,
                        f"Unused parameter(s) in '{contract.func_name}': {', '.join(unused_params)}.",
                    )

                while calls_used < self.MAX_CALLS:
                    raw_repair = client.generate(
                        self._diagnostic_repair_prompt(
                            row.instruction_prompt,
                            api_docs,
                            current_sol,
                            test_code,
                            current_err,
                            current_clues,
                        ),
                        usage=trace.usage,
                    )
                    calls_used += 1
                    if not raw_repair:
                        break
                    verdict = _parse_verdict(raw_repair)
                    cand_sol = _extract_solution_code(raw_repair, contract.func_name)

                    if verdict == "TEST_BUG":
                        if not _is_valid_python(cand_sol) or cand_sol.strip() == best_sol.strip():
                            break

                    cand_ok, cand_static_err, cand_unused, cand_clues = (
                        self._check_static_and_standalone(
                            cand_sol, contract, row.instruction_prompt, enforce_param_usage=False
                        )
                    )
                    if not cand_ok:
                        trace.error_history.append(
                            f"[call{calls_used}_static_standalone] {cand_static_err[:500]}"
                        )
                        current_sol = cand_sol if _is_valid_python(cand_sol) else best_sol
                        current_err = cand_static_err
                        current_clues = list(cand_clues)
                        continue

                    cand_passed, cand_err = run_python_sandbox(
                        _build_test_script(cand_sol, test_code),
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
                    current_clues = list(cand_clues)
                    if cand_unused:
                        current_clues.insert(
                            0,
                            f"Unused parameter(s) in '{contract.func_name}': {', '.join(cand_unused)}.",
                        )

        trace.final_solution = best_sol
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace