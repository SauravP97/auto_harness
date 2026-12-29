import ast
import re
import sys
import time
from dataclasses import dataclass

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox

_STDLIB_MODULES: frozenset[str] = frozenset(
    getattr(sys, "stdlib_module_names", frozenset())
) | frozenset({"builtins", "__future__"})

# Generic English and prompt-boilerplate words excluded from API relevance scoring.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "any", "are", "as", "at", "be", "based", "been",
        "before", "between", "both", "by", "can", "code", "contained",
        "containing", "create", "created", "data", "default", "def", "define",
        "dict", "does", "each", "else", "empty", "ensure", "error", "errors",
        "exception", "exceptions", "false", "file", "following", "for", "from",
        "func", "function", "generate", "generated", "get", "given", "handle",
        "handling", "has", "have", "if", "import", "in", "including", "input",
        "inputs", "int", "into", "is", "it", "its", "list", "make", "may",
        "method", "module", "must", "name", "names", "new", "no", "none",
        "not", "note", "number", "object", "of", "on", "one", "only", "or",
        "other", "out", "output", "outputs", "param", "parameter", "parameters",
        "pass", "provided", "python", "raise", "raises", "return", "returned",
        "returns", "same", "self", "set", "should", "specified", "start",
        "starting", "str", "string", "such", "task", "that", "the", "their",
        "them", "then", "there", "these", "this", "to", "true", "tuple",
        "type", "types", "use", "used", "using", "value", "values", "where",
        "which", "while", "will", "with", "without", "write", "you", "your",
    }
)

_UNAVAILABLE_MARKERS: tuple[str, ...] = (
    "no module named",
    "not installed",
    "could not import",
    "failed to import",
    "unable to introspect",
    "no documentation found",
    "no api",
)

_SECTION_HEADER_RE = re.compile(
    r"^(?:===+\s*(?P<eq>[^=]+?)\s*===+|---+\s*(?P<dash>[^-]+?)\s*---+|"
    r"#{1,4}\s*(?P<hash>.+?)|\[(?P<brack>[A-Za-z0-9_.\-]+)\]|"
    r"(?:Library|Module|Package)\s*:\s*(?P<lbl>[A-Za-z0-9_.\-]+))\s*$",
    flags=re.IGNORECASE,
)

_SIGNATURE_NAME_RE = re.compile(
    r"^(?:[-*•]\s*)?(?:(?:async\s+)?def\s+|class\s+)?"
    r"(?P<qual>[A-Za-z_][A-Za-z0-9_.]*)\s*(?P<sig>\([^)]*\))?"
)


@dataclass
class StarterContext:
    modules: list[str]
    submodules: set[str]
    symbols: set[str]
    entry_name: str | None


@dataclass
class APIEntry:
    lib: str
    symbol_qual: str
    symbol_leaf: str
    header: str
    summary: str
    has_signature: bool
    score: float


def _split_identifier(name: str) -> list[str]:
    """Split camelCase, PascalCase, dotted, and snake_case identifiers into tokens."""
    parts = re.split(r"[^A-Za-z0-9]+", name)
    tokens: list[str] = []
    for part in parts:
        if not part:
            continue
        low = part.lower()
        tokens.append(low)
        sub = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", part)
        sub = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", sub)
        for piece in sub.split("_"):
            piece_low = piece.lower()
            if piece_low and piece_low != low:
                tokens.append(piece_low)
    return tokens


def _extract_starter_context(instruction_prompt: str) -> StarterContext:
    """Parse starter imports, symbols, and entry point name from the prompt."""
    blocks = re.findall(
        r"```(?:python|py)?[ \t]*\n(.*?)```",
        instruction_prompt,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not blocks:
        return StarterContext([], set(), set(), None)

    starter_tree: ast.Module | None = None
    for block in reversed(blocks):
        stripped = block.strip("\n")
        if not stripped.strip():
            continue
        for candidate in (
            stripped,
            f"{stripped.rstrip()}\n    pass\n",
            f"{stripped.rstrip()}\n        pass\n",
        ):
            try:
                tree = ast.parse(candidate)
                if any(
                    isinstance(
                        n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    )
                    for n in tree.body
                ):
                    starter_tree = tree
                    break
            except SyntaxError:
                continue
        if starter_tree is not None:
            break

    if starter_tree is None:
        return StarterContext([], set(), set(), None)

    modules: list[str] = []
    submodules: set[str] = set()
    symbols: set[str] = set()
    entry_name: str | None = None

    for stmt in starter_tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                top = alias.name.split(".")[0]
                if top and top not in modules:
                    modules.append(top)
                if "." in alias.name:
                    submodules.add(alias.name.lower())
                    symbols.add(alias.name.split(".")[-1].lower())
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            top = mod.split(".")[0] if mod else ""
            if top and top not in modules:
                modules.append(top)
            if mod:
                submodules.add(mod.lower())
            for alias in stmt.names:
                if alias.name != "*":
                    symbols.add(alias.name.lower())
                    if mod:
                        submodules.add(f"{mod}.{alias.name}".lower())
        elif isinstance(
            stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            entry_name = stmt.name

    return StarterContext(
        modules=modules,
        submodules=submodules,
        symbols=symbols,
        entry_name=entry_name,
    )


def _extract_problem_keywords(
    instruction_prompt: str, starter: StarterContext
) -> set[str]:
    """Extract meaningful domain/API keywords from the task description."""
    # Remove fenced starter code so parameter boilerplate doesn't skew keywords.
    prose = re.sub(
        r"```.*?```", " ", instruction_prompt, flags=re.DOTALL
    )
    raw_words = re.findall(r"[A-Za-z_][A-Za-z0-9_.\-]*", prose)
    keywords: set[str] = set()
    for word in raw_words:
        for tok in _split_identifier(word):
            if len(tok) >= 3 and tok not in _STOPWORDS:
                keywords.add(tok)
    for sym in starter.symbols:
        for tok in _split_identifier(sym):
            if len(tok) >= 2 and tok not in _STOPWORDS:
                keywords.add(tok)
    return keywords


def _select_target_libraries(
    raw_libs: str, starter: StarterContext
) -> list[str]:
    """Select non-stdlib libraries relevant to the current task."""
    parsed = parse_libs_field(raw_libs)
    candidates: list[str] = []
    seen: set[str] = set()

    # Prioritize libraries explicitly imported in the starter code first,
    # then remaining libraries declared in row.libs.
    for lib in starter.modules + parsed:
        clean = lib.strip()
        if not clean:
            continue
        top = clean.split(".")[0]
        if top in _STDLIB_MODULES:
            continue
        key = top.lower()
        if key not in seen:
            seen.add(key)
            candidates.append(top)
    return candidates


def _call_introspect_safely(libs_arg: str, query: str) -> str:
    """Invoke introspect_libs safely and return empty string on failure."""
    try:
        result = introspect_libs(libs_arg, query)
        return result.strip() if isinstance(result, str) else ""
    except Exception:
        return ""


def _parse_raw_entries(
    raw_text: str, default_lib: str
) -> list[tuple[str, str, list[str]]]:
    """Parse introspect_libs output into (lib, header_line, body_lines) entries."""
    if not raw_text.strip():
        return []

    entries: list[tuple[str, str, list[str]]] = []
    current_lib = default_lib
    cur_header: str | None = None
    cur_body: list[str] = []

    def _flush() -> None:
        nonlocal cur_header, cur_body
        if cur_header is not None:
            entries.append((current_lib, cur_header, cur_body))
        cur_header = None
        cur_body = []

    for raw_line in raw_text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()

        if not stripped:
            _flush()
            continue

        low = stripped.lower()
        if any(marker in low for marker in _UNAVAILABLE_MARKERS):
            continue

        hdr_match = _SECTION_HEADER_RE.match(stripped)
        if hdr_match and "(" not in stripped:
            _flush()
            found_lib = next(
                (g for g in hdr_match.groups() if g), default_lib
            ).strip()
            if found_lib:
                current_lib = found_lib.split()[0].strip("`:* ")
            continue

        is_indented = len(line) > len(line.lstrip(" \t"))
        looks_like_new_api = (
            stripped.startswith(("- ", "* ", "• ", "def ", "async def ", "class "))
            or (
                not is_indented
                and "(" in stripped
                and bool(_SIGNATURE_NAME_RE.match(stripped))
            )
        )

        if cur_header is None:
            cur_header = stripped.lstrip("-*• ").strip()
        elif looks_like_new_api:
            _flush()
            cur_header = stripped.lstrip("-*• ").strip()
        else:
            cur_body.append(stripped)

    _flush()
    return entries


def _compact_entry_text(header: str, body_lines: list[str], max_chars: int = 280) -> str:
    """Keep signature verbatim plus up to two concise informative docstring lines."""
    clean_header = re.sub(r"\s+", " ", header).strip()
    useful_body: list[str] = []
    for line in body_lines:
        compact = re.sub(r"\s+", " ", line).strip()
        if not compact or compact == clean_header:
            continue
        useful_body.append(compact)
        if len(useful_body) >= 2:
            break

    if not useful_body:
        text = clean_header
    else:
        text = f"{clean_header}\n    " + " ".join(useful_body)

    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return text


def _score_and_filter_entries(
    raw_entries: list[tuple[str, str, list[str]]],
    starter: StarterContext,
    keywords: set[str],
    target_libs: list[str],
) -> list[APIEntry]:
    """Score introspected API entries strictly by relevance to the current task."""
    target_lib_set = {lib.lower() for lib in target_libs}
    starter_mod_set = {m.lower() for m in starter.modules}
    scored: list[APIEntry] = []
    seen_keys: set[str] = set()

    for lib, header, body_lines in raw_entries:
        lib_top = lib.split(".")[0].lower()
        if lib_top in _STDLIB_MODULES:
            continue
        if target_lib_set and lib_top not in target_lib_set:
            # Allow submodule/alias headers if they match a starter module.
            if lib_top not in starter_mod_set:
                continue

        match = _SIGNATURE_NAME_RE.match(header)
        qual = match.group("qual") if match else ""
        sig = match.group("sig") or "" if match else ""
        has_sig = bool(sig) or ("(" in header and ")" in header)

        leaf = qual.split(".")[-1] if qual else ""
        if leaf.startswith("_") and leaf != "__init__":
            continue

        dedup_key = f"{lib_top}:{qual.lower() or header[:60].lower()}"
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        qual_low = qual.lower()
        leaf_low = leaf.lower()
        sig_tokens = set(_split_identifier(sig)) - _STOPWORDS
        name_tokens = set(_split_identifier(qual)) - _STOPWORDS - {lib_top}
        body_text = " ".join(body_lines[:4])
        body_tokens = set(_split_identifier(body_text)) - _STOPWORDS - {lib_top}

        score = 0.0
        direct_evidence = False

        # 1. Exact match to a symbol explicitly imported in the starter code.
        if leaf_low and leaf_low in starter.symbols:
            score += 10.0
            direct_evidence = True
        elif qual_low and any(
            qual_low == sub or qual_low.startswith(sub + ".")
            for sub in starter.submodules
        ):
            score += 6.0
            direct_evidence = True

        # 2. Direct keyword matches in the API symbol name.
        name_hits = name_tokens & keywords
        if name_hits:
            score += min(len(name_hits), 3) * 4.0
            direct_evidence = True

        # 3. Keyword matches in signature parameter names.
        sig_hits = sig_tokens & keywords
        if sig_hits:
            score += min(len(sig_hits), 3) * 1.5
            if len(sig_hits) >= 2:
                direct_evidence = True

        # 4. Keyword matches in brief docstring summary (capped to avoid verbosity bias).
        body_hits = body_tokens & keywords
        if body_hits:
            score += min(len(body_hits), 4) * 0.8
            if len(body_hits) >= 2:
                direct_evidence = True

        # 5. Concrete callable signatures are strongly preferred over bare names.
        if has_sig:
            score += 2.0

        # Strict relevance gate: discard unrelated or inconclusive entries.
        if not direct_evidence or score < 4.5:
            continue

        scored.append(
            APIEntry(
                lib=lib_top,
                symbol_qual=qual,
                symbol_leaf=leaf,
                header=header,
                summary=_compact_entry_text(header, body_lines),
                has_signature=has_sig,
                score=score,
            )
        )

    scored.sort(key=lambda e: (-e.score, not e.has_signature, len(e.summary)))
    return scored


def _retrieve_relevant_apis(row: DataSetRow, starter: StarterContext) -> str:
    """Selectively retrieve only problem-relevant installed API signatures."""
    target_libs = _select_target_libraries(row.libs, starter)
    if not target_libs:
        return ""

    keywords = _extract_problem_keywords(row.instruction_prompt, starter)
    raw_entries: list[tuple[str, str, list[str]]] = []

    # Query each non-stdlib library independently so large libraries cannot
    # crowd out smaller domain libraries.
    for lib in target_libs:
        raw_text = _call_introspect_safely(repr([lib]), row.instruction_prompt)
        if not raw_text:
            raw_text = _call_introspect_safely(lib, row.instruction_prompt)
        if raw_text:
            raw_entries.extend(_parse_raw_entries(raw_text, default_lib=lib))

    # Fallback if per-library invocation returned nothing.
    if not raw_entries:
        fallback_raw = _call_introspect_safely(row.libs, row.instruction_prompt)
        if fallback_raw:
            raw_entries.extend(
                _parse_raw_entries(fallback_raw, default_lib=target_libs[0])
            )

    if not raw_entries:
        return ""

    filtered = _score_and_filter_entries(
        raw_entries, starter, keywords, target_libs
    )
    if not filtered:
        return ""

    # Select balanced top entries across relevant libraries within a tight budget.
    max_per_lib = 4
    max_total_entries = 10
    max_total_chars = 1800

    per_lib_counts: dict[str, int] = {}
    selected: list[APIEntry] = []
    total_chars = 0

    for entry in filtered:
        if len(selected) >= max_total_entries:
            break
        if per_lib_counts.get(entry.lib, 0) >= max_per_lib:
            continue
        addition = len(entry.summary) + 6
        if selected and total_chars + addition > max_total_chars:
            continue
        selected.append(entry)
        per_lib_counts[entry.lib] = per_lib_counts.get(entry.lib, 0) + 1
        total_chars += addition

    if not selected:
        return ""

    grouped: dict[str, list[str]] = {}
    for entry in selected:
        grouped.setdefault(entry.lib, []).append(f"- {entry.summary}")

    sections: list[str] = []
    for lib in target_libs:
        if lib.lower() in grouped:
            sections.append(f"[{lib}]\n" + "\n".join(grouped[lib.lower()]))
    for lib_key, lines in grouped.items():
        if not any(lib.lower() == lib_key for lib in target_libs):
            sections.append(f"[{lib_key}]\n" + "\n".join(lines))

    return "\n\n".join(sections).strip()


def _extract_solution(text: str, expected_name: str | None = None) -> str:
    """Extract the complete Python solution block, preferring the entry-point block."""
    if not text:
        return ""
    blocks = re.findall(
        r"```(?:python|py)?[ \t]*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if len(blocks) <= 1:
        return extract_python_code(text).strip()

    matching_blocks: list[str] = []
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
        top_names = {
            node.name
            for node in tree.body
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            )
        }
        if top_names:
            valid_def_blocks.append(code)
            if expected_name and expected_name in top_names:
                matching_blocks.append(code)

    if matching_blocks:
        return max(matching_blocks, key=len)
    if valid_def_blocks:
        return max(valid_def_blocks, key=len)
    if valid_blocks:
        return max(valid_blocks, key=len)
    return extract_python_code(text).strip()


def _check_syntax(code: str) -> str | None:
    """Return a syntax error description if code is empty or unparseable, else None."""
    if not code.strip():
        return "Generated solution is empty."
    try:
        ast.parse(code)
        return None
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}: {exc.msg}"


class SelectiveAPIIntrospectionHarness(AgenticHarness):
    """Selectively injects verified, problem-relevant library API signatures."""

    MAX_CALLS = 2

    def _build_prompt(self, row: DataSetRow, api_context: str) -> str:
        parts = [row.instruction_prompt.strip()]
        if api_context:
            parts.append(
                "Relevant Installed Library API Signatures (verified in this environment):\n"
                f"{api_context}\n\n"
                "When using these libraries, ensure calls match the installed signatures above."
            )
        parts.append(
            "Before coding, briefly consider the exact input/output contract, starter imports, "
            "starter function signature and parameter names, and edge cases (including empty or "
            "degenerate inputs). Keep the solution direct and faithful to the specification "
            "without adding unrequested behavior or extra exceptions, and provide the complete "
            "self-contained code in a single ```python ... ``` block."
        )
        return "\n\n".join(parts)

    def _build_syntax_repair_prompt(
        self, row: DataSetRow, previous_code: str, syntax_error: str
    ) -> str:
        return (
            "The Python solution below has a syntax error. Fix ONLY the syntax error while "
            "preserving the intended implementation and starter signature.\n\n"
            f"Error: {syntax_error}\n\n"
            f"Problem Specification:\n{row.instruction_prompt.strip()}\n\n"
            f"Previous Solution:\n```python\n{previous_code}\n```\n\n"
            "Return ONLY one complete, self-contained ```python ... ``` block."
        )

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SelectiveAPIIntrospectionHarness",
        )

        starter = _extract_starter_context(row.instruction_prompt)
        api_context = _retrieve_relevant_apis(row, starter)

        prompt = self._build_prompt(row, api_context)
        raw = client.generate(prompt, usage=trace.usage, max_output_tokens=8192)
        calls_used = 1
        solution = _extract_solution(raw, starter.entry_name)

        syntax_err = _check_syntax(solution)
        if syntax_err is not None and calls_used < self.MAX_CALLS:
            trace.error_history.append(syntax_err)
            repair_prompt = self._build_syntax_repair_prompt(
                row, solution, syntax_err
            )
            repaired_raw = client.generate(
                repair_prompt, usage=trace.usage, max_output_tokens=8192
            )
            calls_used += 1
            repaired_code = _extract_solution(repaired_raw, starter.entry_name)
            repaired_err = _check_syntax(repaired_code)
            if repaired_err is None:
                solution = repaired_code
            else:
                trace.error_history.append(repaired_err)
                if repaired_code and not solution:
                    solution = repaired_code

        trace.final_solution = solution
        trace.turns_used = calls_used
        trace.latency_sec = round(time.time() - t0, 2)
        return trace