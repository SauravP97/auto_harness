import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code


class ASTVerifiedHarness(AgenticHarness):
    MAX_REPAIRS = 2

    @staticmethod
    def _norm_expr(node: ast.AST) -> str:
        try:
            return repr(ast.literal_eval(node))
        except Exception:
            return ast.unparse(node)

    @classmethod
    def _default_map(cls, fn_args: ast.arguments) -> tuple[dict[str, str], dict[str, str]]:
        pos = fn_args.posonlyargs + fn_args.args
        offset = len(pos) - len(fn_args.defaults)
        pos_defs = {pos[offset + i].arg: cls._norm_expr(d) for i, d in enumerate(fn_args.defaults)}
        kw_defs = {
            a.arg: cls._norm_expr(d)
            for a, d in zip(fn_args.kwonlyargs, fn_args.kw_defaults)
            if d is not None
        }
        return pos_defs, kw_defs

    @staticmethod
    def _extract_expected_signatures(prompt: str) -> dict[str, ast.AST]:
        sigs: dict[str, ast.AST] = {}
        lines = prompt.splitlines()
        i = 0
        while i < len(lines):
            if not re.match(r"^(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(", lines[i]):
                i += 1
                continue
            buf: list[str] = []
            matched = False
            for j in range(i, min(len(lines), i + 15)):
                buf.append(lines[j])
                try:
                    mod = ast.parse("\n".join(buf) + "\n    pass\n")
                except SyntaxError:
                    continue
                if mod.body and isinstance(mod.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
                    sigs.setdefault(mod.body[0].name, mod.body[0])
                    i = j + 1
                    matched = True
                    break
            if not matched:
                i += 1
        return sigs

    @staticmethod
    def _is_stub_body(body: list[ast.stmt]) -> bool:
        for stmt in body:
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                if isinstance(stmt.value.value, str) or stmt.value.value is Ellipsis:
                    continue
            if isinstance(stmt, ast.Raise):
                exc = stmt.exc
                if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                    continue
                if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "NotImplementedError":
                    continue
            return False
        return True

    @classmethod
    def _check_signature(cls, exp: ast.AST, got: ast.AST) -> list[str]:
        issues: list[str] = []
        name = exp.name
        if isinstance(exp, ast.AsyncFunctionDef) != isinstance(got, ast.AsyncFunctionDef):
            kind = "async def" if isinstance(exp, ast.AsyncFunctionDef) else "def"
            issues.append(f"Function '{name}' must use '{kind}'.")
        ea, ga = exp.args, got.args
        e_pos = [a.arg for a in ea.posonlyargs + ea.args]
        g_pos = [a.arg for a in ga.posonlyargs + ga.args]
        if e_pos != g_pos:
            issues.append(f"Function '{name}' parameters mismatch: expected {e_pos}, got {g_pos}.")
        if [a.arg for a in ea.posonlyargs] != [a.arg for a in ga.posonlyargs]:
            issues.append(f"Function '{name}' positional-only parameters mismatch.")
        e_kw, g_kw = [a.arg for a in ea.kwonlyargs], [a.arg for a in ga.kwonlyargs]
        if e_kw != g_kw:
            issues.append(f"Function '{name}' keyword-only parameters mismatch: expected {e_kw}, got {g_kw}.")
        if (ea.vararg.arg if ea.vararg else None) != (ga.vararg.arg if ga.vararg else None):
            issues.append(f"Function '{name}' *args mismatch.")
        if (ea.kwarg.arg if ea.kwarg else None) != (ga.kwarg.arg if ga.kwarg else None):
            issues.append(f"Function '{name}' **kwargs mismatch.")
        e_pdef, e_kdef = cls._default_map(ea)
        g_pdef, g_kdef = cls._default_map(ga)
        if e_pdef != g_pdef:
            issues.append(f"Function '{name}' default arguments mismatch: expected {e_pdef}, got {g_pdef}.")
        if e_kdef != g_kdef:
            issues.append(f"Function '{name}' keyword-only defaults mismatch: expected {e_kdef}, got {g_kdef}.")
        return issues

    @classmethod
    def _analyze_ast(cls, code: str, expected_sigs: dict[str, ast.AST], prompt: str) -> list[str]:
        if not code or not code.strip():
            return ["No Python code block found in model output."]
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]
        top_funcs = {
            node.name: node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        violations: list[str] = []
        if expected_sigs:
            for name, exp_fn in expected_sigs.items():
                got_fn = top_funcs.get(name)
                if got_fn is None:
                    violations.append(f"Missing required top-level function '{name}'.")
                    continue
                violations.extend(cls._check_signature(exp_fn, got_fn))
                if cls._is_stub_body(got_fn.body):
                    violations.append(f"Function '{name}' body is unimplemented (stub only).")
        elif re.search(r"\btask_func\b", prompt) and "task_func" not in top_funcs:
            violations.append("Missing required top-level function 'task_func'.")
        return violations

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="ASTVerifiedHarness")
        libs = parse_libs_field(row.libs)
        lib_docs = (introspect_libs(row.libs, row.instruction_prompt) or "")[:3000]
        expected_sigs = self._extract_expected_signatures(row.instruction_prompt)

        prompt_parts = [
            "Write a complete, self-contained Python solution (with all imports) for the task below.",
            "Match exact function names, parameter names, default values, input/output types, "
            "string literals/labels, exception conditions, and library semantics from the prompt.",
            "Return ONLY one ```python ... ``` block.",
        ]
        if libs:
            prompt_parts.append(f"Libraries: {', '.join(libs)}")
        if lib_docs:
            prompt_parts.append(f"Installed library reference:\n{lib_docs}")
        prompt_parts.append(f"Task:\n{row.instruction_prompt}")

        raw = client.generate("\n\n".join(prompt_parts), usage=trace.usage)
        code = extract_python_code(raw)
        turns = 1
        violations = self._analyze_ast(code, expected_sigs, row.instruction_prompt)

        def score(v: list[str]) -> tuple[int, int]:
            return (1 if any(m.startswith(("SyntaxError", "No Python")) for m in v) else 0, len(v))

        best_code, best_score = code, score(violations)
        while violations and turns < 1 + self.MAX_REPAIRS:
            bullet_list = "\n".join(f"- {v}" for v in violations)
            repair_prompt = (
                "Fix the static-analysis violations in the Python solution below.\n"
                f"Violations:\n{bullet_list}\n\n"
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Previous code:\n```python\n{code}\n```\n\n"
                "Return ONLY the corrected complete solution in one ```python ... ``` block."
            )
            raw = client.generate(repair_prompt, usage=trace.usage)
            turns += 1
            if not raw:
                break
            code = extract_python_code(raw)
            violations = self._analyze_ast(code, expected_sigs, row.instruction_prompt)
            cand_score = score(violations)
            if cand_score <= best_score:
                best_code, best_score = code, cand_score

        trace.final_solution = best_code
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace