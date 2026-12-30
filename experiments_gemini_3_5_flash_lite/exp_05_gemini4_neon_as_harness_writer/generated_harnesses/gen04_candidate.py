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


@dataclass
class _APIEntry:
    qualified_name: str
    leaf_name: str
    root_lib: str
    signature: str
    summary: str


class SelectiveAPISignatureHarness(AgenticHarness):
    """Selectively retrieves and injects only directly relevant installed library API signatures."""

    MAX_SIGNATURES = 6
    MAX_API_CHARS = 850
    MAX_SIG_LEN = 220
    MAX_SUMMARY_LEN = 100

    _STDLIB_MODULES = frozenset(getattr(sys, "stdlib_module_names", frozenset())) | {
        "builtins",
        "typing",
    }

    _GENERIC_WORDS = frozenset(
        {
            "add", "all", "any", "apply", "args", "array", "axis", "bar", "base",
            "bins", "bool", "bytes", "call", "char", "chart", "check", "class",
            "clear", "close", "code", "color", "column", "columns", "config",
            "copy", "count", "create", "data", "date", "dates", "default",
            "delete", "dict", "dims", "dir", "display", "doc", "docs", "dtype",
            "empty", "encode", "decode", "error", "eval", "exec", "exists",
            "field", "figure", "file", "files", "filter", "find", "float",
            "format", "frame", "from", "func", "function", "get", "graph",
            "grid", "group", "head", "header", "height", "help", "hist", "image",
            "import", "index", "info", "init", "input", "insert", "int", "item",
            "items", "join", "key", "keys", "label", "labels", "legend", "len",
            "length", "line", "lines", "list", "load", "log", "lower", "main",
            "make", "map", "match", "max", "mean", "median", "merge", "method",
            "min", "mode", "model", "name", "names", "new", "next", "node",
            "none", "norm", "normal", "null", "num", "number", "object", "open",
            "order", "output", "param", "params", "parse", "path", "plot",
            "point", "points", "pop", "predict", "print", "process", "put",
            "query", "random", "range", "raw", "read", "remove", "render",
            "replace", "request", "reset", "response", "result", "results",
            "return", "round", "row", "rows", "run", "sample", "save", "scale",
            "score", "search", "seed", "select", "self", "series", "server",
            "set", "shape", "show", "size", "sleep", "slice", "sort", "source",
            "split", "start", "state", "stats", "status", "std", "step", "steps",
            "stop", "str", "string", "strip", "style", "sum", "table", "target",
            "task", "test", "text", "time", "title", "token", "train",
            "transform", "true", "tuple", "type", "types", "uniform", "unique",
            "update", "upper", "url", "util", "utils", "valid", "value",
            "values", "var", "version", "view", "width", "word", "words",
            "write",
        }
    )

    _HEADER_RE = re.compile(
        r"^(?:#{1,4}\s*|={2,}\s*|-{2,}\s*|\[|(?:Library|Module|Package)\s*:\s*)"
        r"([A-Za-z_][A-Za-z0-9_.]*)"
        r"(?:\s*={2,}|\s*-{2,}|\]|:)?\s*$"
    )
    _SIG_RE = re.compile(
        r"^(?:[-*•]\s*)?"
        r"(?:(?:async\s+)?def\s+|class\s+)?"
        r"`?([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)`?"
        r"\s*(?::\s*)?\((.*)$"
    )
    _UNINFORMATIVE_PARAMS_RE = re.compile(
        r"^\(\s*(?:self|cls)?\s*,?\s*(?:\*\w+)?\s*,?\s*(?:\*\*\w+)?\s*,?\s*(?:\.\.\.)?\s*\)$"
    )

    @staticmethod
    def _clean_instruction(instruction: str) -> str:
        text = instruction.strip()
        if text.endswith("``") and not text.endswith("```"):
            text += "`"
        return text

    @classmethod
    def _is_stdlib(cls, module_name: str) -> bool:
        root = module_name.split(".")[0].strip()
        return not root or root in cls._STDLIB_MODULES

    @staticmethod
    def _extract_starter_code(instruction: str) -> str:
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", instruction, flags=re.DOTALL)
        if blocks:
            return blocks[-1].strip()
        marker = "You should write self-contained code starting with:"
        idx = instruction.rfind(marker)
        if idx != -1:
            return instruction[idx + len(marker) :].strip().strip("`").strip()
        return ""

    @staticmethod
    def _extract_description_body(instruction: str) -> str:
        cut = len(instruction)
        for marker in (
            "The function should output with:",
            "You should write self-contained code starting with:",
            "```",
        ):
            idx = instruction.find(marker)
            if idx != -1 and idx < cut:
                cut = idx
        return instruction[:cut]

    @classmethod
    def _parse_starter_imports(
        cls, starter_code: str
    ) -> tuple[set[str], set[str], set[str], set[str]]:
        """Return (direct_symbols, direct_paths, imported_submodules, third_party_roots)."""
        direct_symbols: set[str] = set()
        direct_paths: set[str] = set()
        imported_submodules: set[str] = set()
        third_party_roots: set[str] = set()

        if not starter_code:
            return direct_symbols, direct_paths, imported_submodules, third_party_roots

        candidate = starter_code
        non_empty = [ln for ln in starter_code.splitlines() if ln.strip()]
        if non_empty and non_empty[-1].rstrip().endswith(":"):
            candidate = starter_code + "\n    pass\n"

        parsed_ast = None
        try:
            parsed_ast = ast.parse(candidate)
        except SyntaxError:
            import_lines = [
                ln
                for ln in starter_code.splitlines()
                if re.match(r"^\s*(?:import|from)\s+", ln)
            ]
            if import_lines:
                try:
                    parsed_ast = ast.parse("\n".join(import_lines))
                except SyntaxError:
                    parsed_ast = None

        if parsed_ast is not None:
            for node in ast.walk(parsed_ast):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if not cls._is_stdlib(alias.name):
                            root = alias.name.split(".")[0]
                            third_party_roots.add(root)
                            if "." in alias.name:
                                imported_submodules.add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if not cls._is_stdlib(node.module):
                        root = node.module.split(".")[0]
                        third_party_roots.add(root)
                        imported_submodules.add(node.module)
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            direct_symbols.add(alias.name)
                            full = f"{node.module}.{alias.name}"
                            direct_paths.add(full)
                            imported_submodules.add(full)
            return direct_symbols, direct_paths, imported_submodules, third_party_roots

        # Regex fallback if starter code is truncated
        for line in starter_code.splitlines():
            m_from = re.match(r"^\s*from\s+([A-Za-z0-9_.]+)\s+import\s+(.+)$", line)
            if m_from:
                mod = m_from.group(1)
                if not cls._is_stdlib(mod):
                    third_party_roots.add(mod.split(".")[0])
                    imported_submodules.add(mod)
                    for item in m_from.group(2).split(","):
                        sym = item.strip().split(" as ")[0].strip("() ")
                        if sym and sym != "*":
                            direct_symbols.add(sym)
                            direct_paths.add(f"{mod}.{sym}")
                            imported_submodules.add(f"{mod}.{sym}")
                continue
            m_imp = re.match(r"^\s*import\s+([A-Za-z0-9_.]+)", line)
            if m_imp:
                mod = m_imp.group(1)
                if not cls._is_stdlib(mod):
                    third_party_roots.add(mod.split(".")[0])
                    if "." in mod:
                        imported_submodules.add(mod)

        return direct_symbols, direct_paths, imported_submodules, third_party_roots

    @staticmethod
    def _extract_prompt_mentions(
        body: str, third_party_roots: set[str]
    ) -> tuple[set[str], set[str], set[str], set[str]]:
        """Extract explicit API mentions and normalized word bigrams from problem description."""
        dotted_mentions: set[str] = set()
        exact_identifiers: set[str] = set()

        for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b", body):
            token = m.group(1)
            root = token.split(".")[0]
            if root in third_party_roots or token.count(".") >= 1:
                dotted_mentions.add(token)
                leaf = token.split(".")[-1]
                if len(leaf) >= 3:
                    exact_identifiers.add(leaf)

        for m in re.finditer(r"`([A-Za-z_][A-Za-z0-9_.]*)`", body):
            tok = m.group(1)
            if "." in tok:
                dotted_mentions.add(tok)
                exact_identifiers.add(tok.split(".")[-1])
            elif len(tok) >= 3:
                exact_identifiers.add(tok)

        # CamelCase or snake_case API-like identifiers
        for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b", body):
            tok = m.group(1)
            is_snake = "_" in tok and not tok.startswith("_")
            is_camel = any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok)
            if is_snake or is_camel:
                exact_identifiers.add(tok)

        words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", body)]
        word_set = set(words)
        bigrams = {words[i] + words[i + 1] for i in range(len(words) - 1)}
        return dotted_mentions, exact_identifiers, word_set, bigrams

    @classmethod
    def _clean_summary(cls, text: str) -> str:
        s = re.sub(r"\s+", " ", text.strip().strip('"\'`).:-— ')).strip()
        if not s:
            return ""
        # Drop boilerplate doc headers
        if re.match(r"^(?:Parameters|Args|Arguments|Returns|Raises|Examples|Notes|See Also)\b", s):
            return ""
        # Keep first sentence only
        sent = re.split(r"(?<=[.!?])\s+", s, maxsplit=1)[0]
        if len(sent) > cls.MAX_SUMMARY_LEN:
            sent = sent[: cls.MAX_SUMMARY_LEN - 3].rstrip() + "..."
        return sent

    @classmethod
    def _parse_introspected_entries(cls, raw_docs: str) -> list[_APIEntry]:
        entries: list[_APIEntry] = []
        lines = raw_docs.splitlines()
        current_section = ""
        i = 0

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                i += 1
                continue

            m_hdr = cls._HEADER_RE.match(stripped)
            if m_hdr and "(" not in stripped:
                current_section = m_hdr.group(1).strip()
                i += 1
                continue

            m_sig = cls._SIG_RE.match(stripped)
            if not m_sig:
                i += 1
                continue

            raw_name = m_sig.group(1)
            rest = m_sig.group(2)
            # Balance parentheses across up to 4 lines for multiline signatures
            buf = "(" + rest
            depth = buf.count("(") - buf.count(")")
            j = i
            while depth > 0 and j + 1 < len(lines) and (j - i) < 4:
                j += 1
                nxt = lines[j].strip()
                if not nxt:
                    break
                buf += " " + nxt
                depth += nxt.count("(") - nxt.count(")")

            close_idx = -1
            bal = 0
            for idx, ch in enumerate(buf):
                if ch == "(":
                    bal += 1
                elif ch == ")":
                    bal -= 1
                    if bal == 0:
                        close_idx = idx
                        break

            if close_idx == -1:
                i = j + 1
                continue

            params_part = re.sub(r"\s+", " ", buf[: close_idx + 1]).strip()
            trailing = buf[close_idx + 1 :].strip()

            # Optional return annotation before inline summary
            ret_annot = ""
            m_ret = re.match(r"^->\s*([^:—\-]+?)(?:\s*(?:[:—\-]|$))(.*)$", trailing)
            if m_ret:
                ret_annot = " -> " + m_ret.group(1).strip()
                trailing = m_ret.group(2).strip()
            trailing = re.sub(r"^[`:—\-\s]+", "", trailing)

            summary = cls._clean_summary(trailing)
            if not summary and j + 1 < len(lines):
                nxt_line = lines[j + 1]
                nxt_stripped = nxt_line.strip()
                if (
                    nxt_stripped
                    and (nxt_line.startswith((" ", "\t")) or nxt_stripped.startswith('"""'))
                    and not cls._SIG_RE.match(nxt_stripped)
                    and not cls._HEADER_RE.match(nxt_stripped)
                ):
                    summary = cls._clean_summary(nxt_stripped)

            if "." in raw_name:
                qualified_name = raw_name
                root_lib = raw_name.split(".")[0]
            elif current_section:
                qualified_name = f"{current_section}.{raw_name}"
                root_lib = current_section.split(".")[0]
            else:
                qualified_name = raw_name
                root_lib = ""

            leaf_name = qualified_name.split(".")[-1]

            # Skip private names or signatures that carry no concrete parameter names
            if not leaf_name.startswith("_") and len(leaf_name) >= 3:
                if not cls._UNINFORMATIVE_PARAMS_RE.match(params_part):
                    sig_str = f"{qualified_name}{params_part}{ret_annot}"
                    if len(sig_str) > cls.MAX_SIG_LEN:
                        sig_str = sig_str[: cls.MAX_SIG_LEN - 4].rstrip(", ") + "...)"
                    entries.append(
                        _APIEntry(
                            qualified_name=qualified_name,
                            leaf_name=leaf_name,
                            root_lib=root_lib,
                            signature=sig_str,
                            summary=summary,
                        )
                    )

            i = j + 1

        return entries

    def _query_introspect_libs(
        self, row: DataSetRow, libs: list[str], non_stdlib_libs: list[str]
    ) -> str:
        raw_docs = ""
        if non_stdlib_libs and len(non_stdlib_libs) < len(libs):
            serialized = repr(non_stdlib_libs)
            try:
                if parse_libs_field(serialized) == non_stdlib_libs:
                    raw_docs = introspect_libs(serialized, row.instruction_prompt) or ""
            except Exception:
                raw_docs = ""
        if not raw_docs.strip():
            try:
                raw_docs = introspect_libs(row.libs, row.instruction_prompt) or ""
            except Exception:
                raw_docs = ""
        return raw_docs

    def _select_relevant_apis(self, row: DataSetRow, instruction: str) -> str:
        libs = parse_libs_field(row.libs) or []
        starter_code = self._extract_starter_code(instruction)
        (
            direct_symbols,
            direct_paths,
            imported_submodules,
            starter_roots,
        ) = self._parse_starter_imports(starter_code)

        non_stdlib_libs = [lib for lib in libs if not self._is_stdlib(lib)]
        third_party_roots = {lib.split(".")[0] for lib in non_stdlib_libs} | starter_roots
        if not third_party_roots:
            return ""

        raw_docs = self._query_introspect_libs(row, libs, non_stdlib_libs)
        if not raw_docs.strip():
            return ""

        entries = self._parse_introspected_entries(raw_docs)
        if not entries:
            return ""

        body = self._extract_description_body(instruction)
        dotted_mentions, exact_identifiers, word_set, bigrams = self._extract_prompt_mentions(
            body, third_party_roots
        )

        scored: list[tuple[int, _APIEntry]] = []
        for entry in entries:
            if entry.root_lib and self._is_stdlib(entry.root_lib):
                continue

            qname = entry.qualified_name
            leaf = entry.leaf_name
            leaf_lower = leaf.lower()
            leaf_compact = leaf_lower.replace("_", "")

            score = 0
            # Tier 1: Directly imported symbol or path in starter code
            if qname in direct_paths or leaf in direct_symbols:
                score = 100
            # Tier 1b: Function inside an explicitly imported submodule mentioned in description
            elif any(qname.startswith(sub + ".") for sub in imported_submodules):
                if leaf in exact_identifiers or (
                    leaf_lower in word_set and leaf_lower not in self._GENERIC_WORDS
                ):
                    score = 85
            # Tier 2: Explicitly named API identifier in the problem description
            elif qname in dotted_mentions or (
                leaf in exact_identifiers and leaf_lower not in self._GENERIC_WORDS
            ):
                score = 75
            # Tier 3: Distinctive compound API name matching a description bigram or non-generic word
            elif len(leaf_compact) >= 5 and leaf_lower not in self._GENERIC_WORDS:
                if leaf_compact in bigrams or (
                    len(leaf_lower) >= 6 and leaf_lower in word_set
                ):
                    score = 55

            if score >= 55:
                scored.append((score, entry))

        if not scored:
            return ""

        # Deduplicate by leaf name + normalized signature, preferring higher score and qualified names
        scored.sort(
            key=lambda item: (
                -item[0],
                -int("." in item[1].qualified_name),
                len(item[1].signature),
            )
        )
        seen_keys: set[tuple[str, str]] = set()
        selected_lines: list[str] = []
        total_chars = 0

        for _, entry in scored:
            key = (entry.leaf_name, entry.signature)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            line = f"- {entry.signature}"
            if entry.summary and len(line) + len(entry.summary) + 3 <= 240:
                line = f"{line} — {entry.summary}"

            if selected_lines and total_chars + len(line) + 1 > self.MAX_API_CHARS:
                break
            selected_lines.append(line)
            total_chars += len(line) + 1
            if len(selected_lines) >= self.MAX_SIGNATURES:
                break

        return "\n".join(selected_lines)

    @staticmethod
    def _is_valid_syntax(code: str) -> tuple[bool, str]:
        if not code or not code.strip():
            return False, "Empty Python solution generated."
        try:
            ast.parse(code)
            return True, ""
        except SyntaxError as exc:
            return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    def _select_code(self, raw: str, instruction: str) -> str:
        primary = extract_python_code(raw)
        if primary and self._is_valid_syntax(primary)[0]:
            return primary

        func_matches = re.findall(r"def\s+(\w+)\s*\(", instruction)
        target_func = func_matches[-1] if func_matches else None
        blocks = [
            b.strip()
            for b in re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL)
            if b.strip()
        ]
        if target_func:
            pat = rf"\bdef\s+{re.escape(target_func)}\s*\("
            for block in reversed(blocks):
                if re.search(pat, block) and self._is_valid_syntax(block)[0]:
                    return block
        for block in reversed(blocks):
            if self._is_valid_syntax(block)[0]:
                return block
        return primary or raw.strip()

    def _validate_module_load(self, code: str) -> tuple[bool, str]:
        syntax_ok, syntax_err = self._is_valid_syntax(code)
        if not syntax_ok:
            return False, syntax_err

        # Load as a non-__main__ module so any example __main__ guard does not falsely trigger errors
        probe = (
            f"_src = {code!r}\n"
            "exec(compile(_src, '<solution>', 'exec'), {'__name__': 'solution'})\n"
        )
        ok, err = run_python_sandbox(probe, timeout_sec=10)
        if not ok:
            if "Timeout" in err or "timed out" in err.lower():
                return True, ""
            return False, f"Module import/definition error: {err}"
        return True, ""

    @staticmethod
    def _build_prompt(instruction: str, api_context: str) -> str:
        base = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{instruction}\n"
        )
        if not api_context:
            return base
        return (
            f"{base}\n"
            "Relevant installed API signatures for reference (match exact parameter names when calling them):\n"
            f"{api_context}\n"
        )

    @staticmethod
    def _build_repair_prompt(
        instruction: str, broken_code: str, error_msg: str, api_context: str
    ) -> str:
        api_section = (
            "\nRelevant installed API signatures for reference:\n"
            f"{api_context}\n"
            if api_context
            else ""
        )
        return (
            "The Python solution below failed syntax or module-import validation.\n"
            "Fix the error while keeping the solution faithful to the task.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"{instruction}\n"
            f"{api_section}\n"
            f"Previous code:\n```python\n{broken_code}\n```\n\n"
            f"Validation error:\n{error_msg}\n"
        )

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="SelectiveAPISignatureHarness",
        )
        instruction = self._clean_instruction(row.instruction_prompt)
        api_context = self._select_relevant_apis(row, instruction)

        prompt = self._build_prompt(instruction, api_context)
        raw = client.generate(prompt, usage=trace.usage)
        calls = 1
        solution = self._select_code(raw, instruction)

        valid, err_msg = self._validate_module_load(solution)
        if not valid:
            trace.error_history.append(err_msg)
            repair_prompt = self._build_repair_prompt(
                instruction, solution, err_msg, api_context
            )
            raw_repaired = client.generate(repair_prompt, usage=trace.usage)
            calls += 1
            if raw_repaired:
                repaired = self._select_code(raw_repaired, instruction)
                rep_valid, rep_err = self._validate_module_load(repaired)
                if rep_valid:
                    solution = repaired
                else:
                    trace.error_history.append(rep_err)
                    if not self._is_valid_syntax(solution)[0] and self._is_valid_syntax(repaired)[0]:
                        solution = repaired

        trace.final_solution = solution
        trace.turns_used = calls
        trace.latency_sec = round(time.time() - t0, 2)
        return trace