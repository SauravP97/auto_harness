import ast
import re
import time
from dataclasses import dataclass, field
from typing import Any

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_STARTER_CUE_RE = re.compile(
    r"(?:starting with|starter code|code template|complete the following|"
    r"implement the following|begin with|function signature)\s*:?\s*$",
    flags=re.IGNORECASE,
)

_VERDICT_RE = re.compile(
    r"(?im)^\s*\*{0,2}VERDICT\*{0,2}\s*:\s*\*{0,2}(PASS|REVISE)\*{0,2}\b"
)

_NO_VIOLATION_RE = re.compile(
    r"^(?:none|no(?:\s+concrete)?\s+violations?(?:\s+found)?|n/?a)\.?$",
    flags=re.IGNORECASE,
)


@dataclass
class StarterImport:
    module: str
    name: str
    bound_name: str


@dataclass
class FunctionContract:
    name: str
    is_async: bool
    posonlyargs: list[str]
    args: list[str]
    kwonlyargs: list[str]
    vararg: str | None
    kwarg: str | None
    pos_default_params: set[str]
    kw_default_params: set[str]
    raw_header: str


@dataclass
class ClassContract:
    name: str
    methods: dict[str, FunctionContract] = field(default_factory=dict)


@dataclass
class StarterContract:
    functions: dict[str, FunctionContract] = field(default_factory=dict)
    classes: dict[str, ClassContract] = field(default_factory=dict)
    constants: dict[str, str] = field(default_factory=dict)
    imports: list[StarterImport] = field(default_factory=list)
    starter_code: str = ""

    @property
    def entry_names(self) -> set[str]:
        return set(self.functions.keys()) | set(self.classes.keys())


def _parse_starter_ast(block: str) -> ast.Module | None:
    """Parse a potentially incomplete starter code block into an AST."""
    stripped = block.strip("\n")
    if not stripped.strip():
        return None

    non_empty = [line for line in stripped.splitlines() if line.strip()]
    code_lines = [line for line in non_empty if not line.lstrip().startswith("#")]
    ref_line = code_lines[-1] if code_lines else non_empty[-1]
    indent = len(ref_line) - len(ref_line.lstrip(" "))

    candidates = [
        stripped,
        f"{stripped.rstrip()}\n{' ' * (indent + 4)}pass\n",
        f"{stripped.rstrip()}\n    pass\n",
    ]
    if indent > 0:
        candidates.append(f"{stripped.rstrip()}\n{' ' * indent}pass\n")

    for candidate in candidates:
        try:
            return ast.parse(candidate)
        except SyntaxError:
            continue
    return None


def _build_function_contract(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> FunctionContract:
    args_node = node.args
    posonly = [a.arg for a in args_node.posonlyargs]
    regular = [a.arg for a in args_node.args]
    kwonly = [a.arg for a in args_node.kwonlyargs]
    all_pos = posonly + regular

    pos_default_params: set[str] = set()
    if args_node.defaults:
        pos_default_params = set(all_pos[len(all_pos) - len(args_node.defaults) :])

    kw_default_params = {
        param
        for param, default in zip(kwonly, args_node.kw_defaults)
        if default is not None
    }

    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    try:
        header = f"{prefix} {node.name}({ast.unparse(args_node)}):"
    except Exception:
        header = f"{prefix} {node.name}(...):"

    return FunctionContract(
        name=node.name,
        is_async=isinstance(node, ast.AsyncFunctionDef),
        posonlyargs=posonly,
        args=regular,
        kwonlyargs=kwonly,
        vararg=args_node.vararg.arg if args_node.vararg else None,
        kwarg=args_node.kwarg.arg if args_node.kwarg else None,
        pos_default_params=pos_default_params,
        kw_default_params=kw_default_params,
        raw_header=header,
    )


def _extract_starter_contract(instruction_prompt: str) -> StarterContract:
    """Extract starter entry points, signatures, constants, and imports."""
    matches = list(
        re.finditer(
            r"```(?:python|py)?[ \t]*\n(.*?)```",
            instruction_prompt,
            flags=re.DOTALL | re.IGNORECASE,
        )
    )
    if not matches:
        return StarterContract()

    candidates: list[tuple[bool, str, ast.Module]] = []
    for match in matches:
        block = match.group(1)
        tree = _parse_starter_ast(block)
        if tree is None:
            continue
        has_entry = any(
            isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            )
            for stmt in tree.body
        )
        if not has_entry:
            continue
        prefix_text = instruction_prompt[max(0, match.start() - 160) : match.start()]
        is_cued = bool(_STARTER_CUE_RE.search(prefix_text.strip()))
        candidates.append((is_cued, block.strip(), tree))

    if not candidates:
        return StarterContract()

    cued = [item for item in candidates if item[0]]
    _, starter_block, tree = cued[-1] if cued else candidates[-1]

    contract = StarterContract(starter_code=starter_block)
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".")[0]
                contract.imports.append(
                    StarterImport(
                        module=alias.name,
                        name=alias.name.split(".")[-1],
                        bound_name=bound,
                    )
                )
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                contract.imports.append(
                    StarterImport(
                        module=mod,
                        name=alias.name,
                        bound_name=bound,
                    )
                )
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    try:
                        contract.constants[target.id] = ast.unparse(stmt.value)
                    except Exception:
                        contract.constants[target.id] = ""
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                try:
                    contract.constants[stmt.target.id] = ast.unparse(stmt.value)
                except Exception:
                    contract.constants[stmt.target.id] = ""
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            contract.functions[stmt.name] = _build_function_contract(stmt)
        elif isinstance(stmt, ast.ClassDef):
            methods: dict[str, FunctionContract] = {}
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods[item.name] = _build_function_contract(item)
            contract.classes[stmt.name] = ClassContract(
                name=stmt.name, methods=methods
            )

    return contract


def _extract_solution(text: str, expected_names: set[str] | None = None) -> str:
    """Extract the complete Python solution block, preferring entry-point blocks."""
    if not text or not text.strip():
        return ""

    blocks = re.findall(
        r"```(?:python|py)?[ \t]*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if len(blocks) <= 1:
        return extract_python_code(text).strip()

    expected = expected_names or set()
    matching_entry_blocks: list[str] = []
    valid_def_blocks: list[str] = []
    valid_blocks: list[str] = []

    for block in blocks:
        code = block.strip()
        if not code:
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        valid_blocks.append(code)
        top_entries = {
            stmt.name
            for stmt in tree.body
            if isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            )
        }
        if top_entries:
            valid_def_blocks.append(code)
            if expected and (top_entries & expected):
                matching_entry_blocks.append(code)

    if matching_entry_blocks:
        return max(matching_entry_blocks, key=len)
    if valid_def_blocks:
        return max(valid_def_blocks, key=len)
    if valid_blocks:
        return max(valid_blocks, key=len)
    return extract_python_code(text).strip()


def _is_stub_body(body: list[ast.stmt]) -> bool:
    """Return True if a function body is only docstring / pass / Ellipsis / NotImplementedError."""
    meaningful: list[ast.stmt] = []
    for idx, stmt in enumerate(body):
        if (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        if isinstance(stmt, ast.Pass):
            continue
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is Ellipsis
        ):
            continue
        meaningful.append(stmt)

    if not meaningful:
        return True

    if len(meaningful) == 1 and isinstance(meaningful[0], ast.Raise):
        exc = meaningful[0].exc
        if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
            return True
        if (
            isinstance(exc, ast.Call)
            and isinstance(exc.func, ast.Name)
            and exc.func.id == "NotImplementedError"
        ):
            return True
    return False


def _compare_signature(
    expected: FunctionContract,
    actual_node: ast.FunctionDef | ast.AsyncFunctionDef,
    qualname: str,
) -> list[str]:
    actual = _build_function_contract(actual_node)
    issues: list[str] = []

    if expected.is_async != actual.is_async:
        issues.append(
            f"Function '{qualname}' async mismatch (required header: `{expected.raw_header}`)."
        )

    for attr in ("posonlyargs", "args", "kwonlyargs", "vararg", "kwarg"):
        exp_val = getattr(expected, attr)
        act_val = getattr(actual, attr)
        if exp_val != act_val:
            issues.append(
                f"Signature mismatch for '{qualname}' ({attr}): expected {exp_val!r}, "
                f"got {act_val!r} (required header: `{expected.raw_header}`)."
            )

    missing_pos = sorted(expected.pos_default_params - actual.pos_default_params)
    if missing_pos:
        issues.append(
            f"Missing default value(s) in '{qualname}' for parameter(s) {missing_pos} "
            f"(required header: `{expected.raw_header}`)."
        )
    missing_kw = sorted(expected.kw_default_params - actual.kw_default_params)
    if missing_kw:
        issues.append(
            f"Missing keyword-only default value(s) in '{qualname}' for {missing_kw} "
            f"(required header: `{expected.raw_header}`)."
        )

    return issues


def _audit_solution_ast(
    code: str, contract: StarterContract
) -> tuple[int, list[str], list[str]]:
    """Run deterministic AST audit on a candidate solution.

    Returns:
        (hard_severity, hard_defects, advisory_signals)
        hard_severity: 0=valid syntax & contract, 2=contract/stub defect, 3=empty/syntax error.
    """
    if not code or not code.strip():
        return 3, ["Generated solution is empty."], []

    try:
        tree = ast.parse(code)
        compile(tree, "<solution>", "exec")
    except SyntaxError as exc:
        return 3, [f"SyntaxError at line {exc.lineno}: {exc.msg}"], []

    hard_defects: list[str] = []
    advisory_signals: list[str] = []

    top_defs: dict[str, ast.stmt] = {}
    defined_consts: set[str] = set()
    for stmt in tree.body:
        if isinstance(
            stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            top_defs[stmt.name] = stmt
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    top_defs[target.id] = stmt
                    defined_consts.add(target.id)
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                top_defs[stmt.target.id] = stmt
                defined_consts.add(stmt.target.id)

    # 1. Check required starter functions and signatures.
    for fname, expected in contract.functions.items():
        node = top_defs.get(fname)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            hard_defects.append(
                f"Missing required top-level function '{fname}' "
                f"(required header: `{expected.raw_header}`)."
            )
            continue
        hard_defects.extend(_compare_signature(expected, node, fname))
        if _is_stub_body(node.body):
            hard_defects.append(f"Function '{fname}' has an empty or stub body.")

    # 2. Check required starter classes and methods.
    for cname, expected_cls in contract.classes.items():
        node = top_defs.get(cname)
        if not isinstance(node, ast.ClassDef):
            hard_defects.append(f"Missing required top-level class '{cname}'.")
            continue
        methods = {
            item.name: item
            for item in node.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for mname, expected_method in expected_cls.methods.items():
            mnode = methods.get(mname)
            if mnode is None:
                hard_defects.append(
                    f"Missing required method '{cname}.{mname}' "
                    f"(required header: `{expected_method.raw_header}`)."
                )
                continue
            hard_defects.extend(
                _compare_signature(expected_method, mnode, f"{cname}.{mname}")
            )
            if _is_stub_body(mnode.body):
                hard_defects.append(
                    f"Method '{cname}.{mname}' has an empty or stub body."
                )

    # 3. Collect referenced names/attributes and aliased imports for advisory signals.
    loaded_names: set[str] = set()
    loaded_attrs: set[str] = set()
    solution_import_aliases: dict[tuple[str, str], set[str]] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                solution_import_aliases.setdefault(
                    (alias.name, alias.name.split(".")[-1]), set()
                ).add(bound)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                if alias.name != "*":
                    bound = alias.asname or alias.name
                    solution_import_aliases.setdefault((mod, alias.name), set()).add(
                        bound
                    )
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            loaded_attrs.add(node.attr)

    # Advisory: missing or unused starter constants.
    for const_name in contract.constants:
        if const_name not in defined_consts:
            advisory_signals.append(
                f"Starter constant '{const_name}' is not defined at module level."
            )
        elif const_name not in loaded_names:
            advisory_signals.append(
                f"Starter constant '{const_name}' is defined but never referenced in the code."
            )

    # Advisory: unused starter imports (often signals misunderstood input type or API).
    unused_imports: list[str] = []
    for imp in contract.imports:
        candidate_names = {imp.bound_name, imp.name}
        candidate_names |= solution_import_aliases.get((imp.module, imp.name), set())
        top_mod = imp.module.split(".")[0] if imp.module else ""
        is_used = bool(candidate_names & loaded_names) or (
            imp.name in loaded_attrs and (not top_mod or top_mod in loaded_names)
        )
        if not is_used:
            unused_imports.append(imp.bound_name)

    if unused_imports:
        advisory_signals.append(
            "Starter import(s) unused in the solution body: "
            + ", ".join(unused_imports)
            + ". Check whether this reflects a missed requirement, wrong input representation, "
            "or incompatible library usage (ignore if genuinely unnecessary)."
        )

    hard_severity = 2 if hard_defects else 0
    return hard_severity, hard_defects, advisory_signals


def _parse_critique_response(text: str) -> tuple[str, str]:
    """Parse reviewer response into (verdict, violations_summary)."""
    if not text or not text.strip():
        return "PASS", ""

    match = _VERDICT_RE.search(text)
    if not match:
        return "PASS", ""

    verdict = match.group(1).upper()
    if verdict == "PASS":
        return "PASS", ""

    remainder = text[match.end() :].strip()
    viol_match = re.search(r"(?im)^\s*\*{0,2}VIOLATIONS?\*{0,2}\s*:\s*", remainder)
    violations_text = (
        remainder[viol_match.end() :].strip() if viol_match else remainder
    )

    if not violations_text or _NO_VIOLATION_RE.match(violations_text):
        return "PASS", ""

    return "REVISE", violations_text


class GenerateCritiqueRefineHarness(AgenticHarness):
    """Generates an initial solution, independently audits it against the spec, and refines only on concrete violations."""

    MAX_CALLS = 4

    def _build_initial_prompt(self, row: DataSetRow) -> str:
        _ = parse_libs_field(row.libs)
        return (
            f"{row.instruction_prompt.strip()}\n\n"
            "Before coding, briefly consider the exact input/output contract, starter imports, "
            "starter function signature and constants, and edge cases (including empty or "
            "degenerate inputs). Keep the solution direct and faithful to the specification "
            "without adding unrequested behavior or extra exceptions, and provide the complete "
            "self-contained code in a single ```python ... ``` block."
        )

    def _build_critique_prompt(
        self,
        row: DataSetRow,
        candidate_code: str,
        hard_defects: list[str],
        advisory_signals: list[str],
    ) -> str:
        sections = [
            "You are an independent, conservative code auditor verifying whether a candidate "
            "Python solution violates the original problem specification.",
            f"Original Problem Specification:\n{row.instruction_prompt.strip()}",
            f"Candidate Solution:\n```python\n{candidate_code}\n```",
        ]

        if hard_defects:
            defect_lines = "\n".join(f"- {d}" for d in hard_defects)
            sections.append(
                "Objective Static Check Failures (confirmed defects):\n" + defect_lines
            )

        if advisory_signals:
            signal_lines = "\n".join(f"- {s}" for s in advisory_signals)
            sections.append(
                "Static Audit Notes (verify against the spec; ignore if harmless):\n"
                + signal_lines
            )

        sections.append(
            "Audit Checklist — check ONLY for concrete, verifiable correctness violations:\n"
            "1. Starter Contract: Does the solution preserve the exact starter function/class "
            "name, parameter names, parameter order, default values, and module constants? "
            "(If a parameter shadows an import, alias the import rather than renaming the parameter.)\n"
            "2. Starter Imports & API Usage: Are starter-imported libraries used compatibly "
            "and as implied by the specification? If a starter import is unused, check whether "
            "that indicates a misunderstood input format, missed step, or broken library API.\n"
            "3. Exact Input/Output Semantics: Does the code match the stated input types, units, "
            "formats, return types, tuple order, column/key names, plot requirements, exact "
            "message strings, and output file naming without inventing unrequested formats or suffixes?\n"
            "4. Exception Contract: Does it raise the exact exception classes and conditions "
            "explicitly required by the prompt (matching built-in vs library-qualified names)? "
            "Does it avoid raising unrequested exceptions on valid/empty inputs and avoid "
            "silently swallowing or clamping genuinely invalid inputs?\n"
            "5. Concrete Edge-Case Crashes & Logic Bugs: Will empty, zero, or degenerate inputs "
            "cause an unhandled crash or clearly wrong output (e.g., plotting empty data, "
            "off-by-one/type errors, missing output directory creation)?\n\n"
            "Strict Non-Regression Rules:\n"
            "- Do NOT flag code style, readability, docstrings, comments, variable names, "
            "or alternative valid implementations.\n"
            "- Do NOT invent undocumented requirements, extra parameters, or extra validation.\n"
            "- Most solutions are already correct or close to correct. If no concrete correctness "
            "violation exists, you MUST output VERDICT: PASS.\n\n"
            "Response Format:\n"
            "If there are NO concrete correctness violations, respond with ONLY:\n"
            "VERDICT: PASS\n\n"
            "If there ARE concrete correctness violations, respond with:\n"
            "VERDICT: REVISE\n"
            "VIOLATIONS:\n"
            "1. <Concise description of the exact spec requirement violated, the buggy code, and the minimal fix>"
        )
        return "\n\n".join(sections)

    def _build_refine_prompt(
        self,
        row: DataSetRow,
        initial_code: str,
        violations: str,
        hard_defects: list[str],
    ) -> str:
        defect_block = violations.strip()
        if hard_defects:
            hard_text = "\n".join(f"- {d}" for d in hard_defects)
            if defect_block:
                defect_block = (
                    f"Confirmed Static Defects:\n{hard_text}\n\n"
                    f"Specification Review Violations:\n{defect_block}"
                )
            else:
                defect_block = f"Confirmed Static Defects:\n{hard_text}"

        return (
            "Revise the Python solution below to fix ONLY the concrete correctness violations "
            "listed in the specification audit.\n\n"
            f"Original Problem Specification:\n{row.instruction_prompt.strip()}\n\n"
            f"Initial Solution:\n```python\n{initial_code}\n```\n\n"
            f"Violations to Fix:\n{defect_block}\n\n"
            "Refinement Rules:\n"
            "- Make the minimal targeted edits necessary to resolve the listed violations.\n"
            "- Preserve all working logic and avoid rewriting unrelated parts of the solution.\n"
            "- Preserve the exact starter function signature, parameter names, default values, "
            "and starter module-level constants.\n"
            "- Do NOT add unrequested parameters, behaviors, or extra exceptions.\n"
            "- Return ONLY one complete, self-contained ```python ... ``` block."
        )

    def _build_static_rescue_prompt(
        self,
        row: DataSetRow,
        broken_code: str,
        hard_defects: list[str],
    ) -> str:
        defect_lines = "\n".join(f"- {d}" for d in hard_defects)
        return (
            "The Python solution below has syntax or starter-signature defects. "
            "Fix ONLY these defects while preserving the intended implementation.\n\n"
            f"Defects:\n{defect_lines}\n\n"
            f"Original Problem Specification:\n{row.instruction_prompt.strip()}\n\n"
            f"Solution:\n```python\n{broken_code}\n```\n\n"
            "Return ONLY one complete, self-contained ```python ... ``` block."
        )

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="GenerateCritiqueRefineHarness",
        )

        contract = _extract_starter_contract(row.instruction_prompt)
        expected_names = contract.entry_names

        # Call 1: Generate initial solution cleanly and directly.
        raw_initial = client.generate(
            self._build_initial_prompt(row),
            usage=trace.usage,
            max_output_tokens=8192,
        )
        calls_used = 1
        initial_code = _extract_solution(raw_initial, expected_names)

        init_sev, init_hard_defects, advisory_signals = _audit_solution_ast(
            initial_code, contract
        )
        if init_hard_defects:
            trace.error_history.extend(init_hard_defects)

        best_code = initial_code
        best_sev = init_sev
        best_hard_defects = list(init_hard_defects)

        # Call 2: Independent review against the original specification.
        verdict = "PASS"
        violations_text = ""
        if initial_code and calls_used < self.MAX_CALLS:
            critique_prompt = self._build_critique_prompt(
                row, initial_code, init_hard_defects, advisory_signals
            )
            raw_critique = client.generate(
                critique_prompt,
                usage=trace.usage,
                max_output_tokens=2048,
            )
            calls_used += 1
            verdict, violations_text = _parse_critique_response(raw_critique)

        needs_refinement = (verdict == "REVISE" and bool(violations_text)) or (
            init_sev > 0
        )

        if verdict == "REVISE" and violations_text:
            summary = violations_text.strip()
            if len(summary) > 1000:
                summary = summary[:997].rstrip() + "..."
            trace.error_history.append(f"Critique violations:\n{summary}")

        # Call 3: Targeted refinement ONLY if concrete violations or hard defects exist.
        if needs_refinement and calls_used < self.MAX_CALLS:
            refine_prompt = self._build_refine_prompt(
                row, initial_code, violations_text, init_hard_defects
            )
            raw_refined = client.generate(
                refine_prompt,
                usage=trace.usage,
                max_output_tokens=8192,
            )
            calls_used += 1
            refined_code = _extract_solution(raw_refined, expected_names)

            if refined_code:
                rep_sev, rep_hard_defects, _ = _audit_solution_ast(
                    refined_code, contract
                )
                # Accept refined code unless it introduces a syntax/signature regression.
                is_regression = (rep_sev > best_sev) or (
                    rep_sev == best_sev
                    and rep_sev > 0
                    and len(rep_hard_defects) > len(best_hard_defects)
                )
                if not is_regression:
                    best_code = refined_code
                    best_sev = rep_sev
                    best_hard_defects = rep_hard_defects
                else:
                    trace.error_history.extend(
                        f"Refinement rejected due to static defect: {d}"
                        for d in rep_hard_defects
                    )

        # Call 4 (rare fallback): Rescue ONLY if final candidate still has syntax/signature errors.
        if best_sev > 0 and best_hard_defects and calls_used < self.MAX_CALLS:
            rescue_prompt = self._build_static_rescue_prompt(
                row, best_code, best_hard_defects
            )
            raw_rescued = client.generate(
                rescue_prompt,
                usage=trace.usage,
                max_output_tokens=4096,
            )
            calls_used += 1
            rescued_code = _extract_solution(raw_rescued, expected_names)
            if rescued_code:
                res_sev, res_hard_defects, _ = _audit_solution_ast(
                    rescued_code, contract
                )
                if (res_sev, len(res_hard_defects)) < (
                    best_sev,
                    len(best_hard_defects),
                ):
                    best_code = rescued_code
                    best_sev = res_sev
                    best_hard_defects = res_hard_defects
                elif res_hard_defects:
                    trace.error_history.extend(res_hard_defects)

        trace.final_solution = best_code
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace