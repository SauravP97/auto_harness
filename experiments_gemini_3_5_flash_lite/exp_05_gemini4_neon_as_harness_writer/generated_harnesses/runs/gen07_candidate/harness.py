import ast
import json
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class RegressionAwareVerifyHarness(AgenticHarness):
    """Regression-aware harness that preserves the original draft unless a
    confirmed specification defect is resolved without breaking previously
    satisfied requirements."""

    MAX_CALLS = 4
    _MARKER_START = "__VERIFY_JSON_START__"
    _MARKER_END = "__VERIFY_JSON_END__"
    _INFRA_MARKERS = (
        "timed out",
        "timeoutexpired",
        "memoryerror",
        "tclerror",
        "no display name",
        "resource temporarily unavailable",
        "permissionerror",
    )

    @staticmethod
    def _clean_instruction(instruction: str) -> str:
        text = instruction.strip()
        if text.endswith("``") and not text.endswith("```"):
            text += "`"
        return text

    @classmethod
    def _is_infra(cls, text: str) -> bool:
        low = (text or "").lower()
        return any(m in low for m in cls._INFRA_MARKERS)

    @staticmethod
    def _is_valid_syntax(code: str) -> bool:
        if not code or not code.strip():
            return False
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    @staticmethod
    def _extract_starter_contract(instruction: str) -> dict:
        marker = "You should write self-contained code starting with:"
        idx = instruction.rfind(marker)
        region = instruction[idx + len(marker) :] if idx != -1 else instruction
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", region, flags=re.DOTALL)
        starter = blocks[-1].strip() if blocks else (region.strip().strip("`").strip() if idx != -1 else "")
        contract: dict = {"sig": None, "constants": []}
        if not starter:
            return contract

        candidate = starter
        non_empty = [ln for ln in starter.splitlines() if ln.strip()]
        if non_empty and non_empty[-1].rstrip().endswith(":"):
            candidate = starter + "\n    pass\n"
        try:
            tree = ast.parse(candidate)
        except SyntaxError:
            return contract

        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id.isupper():
                        contract["constants"].append(tgt.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                contract["sig"] = {
                    "name": node.name,
                    "is_async": isinstance(node, ast.AsyncFunctionDef),
                    "pos_args": [a.arg for a in node.args.posonlyargs + node.args.args],
                    "kwonly_args": [a.arg for a in node.args.kwonlyargs],
                    "has_vararg": node.args.vararg is not None,
                    "has_kwarg": node.args.kwarg is not None,
                }
        return contract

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
    def _select_code(cls, raw: str, expected_func: str | None = None) -> str:
        primary = extract_python_code(raw)
        func_pat = rf"\bdef\s+{re.escape(expected_func)}\s*\(" if expected_func else None
        if primary and cls._is_valid_syntax(primary):
            if not func_pat or re.search(func_pat, primary):
                return primary
        blocks = [
            b.strip()
            for b in re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL)
            if b.strip()
        ]
        if func_pat:
            for block in reversed(blocks):
                if re.search(func_pat, block) and cls._is_valid_syntax(block):
                    return block
        for block in reversed(blocks):
            if cls._is_valid_syntax(block):
                return block
        return primary or raw.strip()

    @classmethod
    def _select_test_code(cls, raw: str) -> str:
        primary = extract_python_code(raw)
        if primary and cls._is_valid_syntax(primary) and "TestCase" in primary:
            return primary
        blocks = [
            b.strip()
            for b in re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL)
            if b.strip()
        ]
        for block in reversed(blocks):
            if "TestCase" in block and cls._is_valid_syntax(block):
                return block
        for block in reversed(blocks):
            if cls._is_valid_syntax(block):
                return block
        return primary or raw.strip()

    @staticmethod
    def _extract_test_names(tests: str) -> list[str]:
        if not tests or not tests.strip():
            return []
        try:
            tree = ast.parse(tests)
        except SyntaxError:
            return []
        names: list[str] = []
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            is_tc = any(
                (isinstance(b, ast.Name) and "TestCase" in b.id)
                or (isinstance(b, ast.Attribute) and "TestCase" in b.attr)
                for b in node.bases
            )
            if not is_tc:
                continue
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("test"):
                    names.append(f"{node.name}.{item.name}")
        return sorted(set(names))

    def _validate_solution(
        self,
        code: str,
        contract: dict,
        required_constants: list[str] | None = None,
    ) -> list[str]:
        if not code or not code.strip():
            return ["Empty solution."]
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

        errors: list[str] = []
        sig = contract.get("sig")
        if sig is not None:
            funcs = {
                n.name: n
                for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            fn = funcs.get(sig["name"])
            if fn is None:
                errors.append(f"Missing required function '{sig['name']}'.")
            else:
                if isinstance(fn, ast.AsyncFunctionDef) != sig["is_async"]:
                    errors.append(f"Function '{sig['name']}' async/sync mismatch.")
                got_pos = [a.arg for a in fn.args.posonlyargs + fn.args.args]
                if got_pos != sig["pos_args"]:
                    errors.append(
                        f"Parameter mismatch for '{sig['name']}': expected {sig['pos_args']}, got {got_pos}."
                    )
                got_kw = [a.arg for a in fn.args.kwonlyargs]
                if got_kw != sig["kwonly_args"]:
                    errors.append(
                        f"Keyword-only parameter mismatch for '{sig['name']}': expected {sig['kwonly_args']}, got {got_kw}."
                    )
                if (fn.args.vararg is not None) != sig["has_vararg"]:
                    errors.append(f"*args mismatch for '{sig['name']}'.")
                if (fn.args.kwarg is not None) != sig["has_kwarg"]:
                    errors.append(f"**kwargs mismatch for '{sig['name']}'.")
                if self._is_stub_body(fn.body):
                    errors.append(f"Function '{sig['name']}' has an unimplemented stub body.")

        if required_constants:
            defined_names: set[str] = set()
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            defined_names.add(tgt.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    defined_names.add(node.target.id)
            for const_name in required_constants:
                if const_name not in defined_names:
                    errors.append(f"Missing starter constant '{const_name}'.")

        if errors:
            return errors

        probe = (
            "import os\n"
            "os.environ.setdefault('MPLBACKEND', 'Agg')\n"
            f"_src = {code!r}\n"
            "exec(compile(_src, '<solution>', 'exec'), {'__name__': 'solution_module'})\n"
        )
        ok, err = run_python_sandbox(probe, timeout_sec=6)
        if not ok and not self._is_infra(err):
            errors.append(f"Module load error: {err.strip()[-800:]}")
        return errors

    @staticmethod
    def _defined_constants(code: str, starter_constants: list[str]) -> list[str]:
        if not starter_constants or not code.strip():
            return []
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []
        defined: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        defined.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                defined.add(node.target.id)
        return [c for c in starter_constants if c in defined]

    def _build_runner_script(self, solution: str, tests: str, min_ran: int) -> str:
        return (
            "import os as _os\n"
            "_os.environ.setdefault('MPLBACKEND', 'Agg')\n"
            "def _run_verification(_sol_src, _test_src, _min_ran):\n"
            "    import io as _io, json as _json, sys as _sys, traceback as _tb, unittest as _ut\n"
            "    _orig_exit = _sys.exit\n"
            "    _orig_stderr = _sys.stderr\n"
            "    _orig_stdout = _sys.stdout\n"
            f"    _ms = {self._MARKER_START!r}\n"
            f"    _me = {self._MARKER_END!r}\n"
            "    def _emit_fail(_payload):\n"
            "        _sys.stdout = _orig_stdout\n"
            "        _sys.stderr = _orig_stderr\n"
            "        _orig_stderr.write('\\n' + _ms + _json.dumps(_payload) + _me + '\\n')\n"
            "        _orig_stderr.flush()\n"
            "        _orig_exit(1)\n"
            "    def _blocked_exit(code=0):\n"
            "        raise RuntimeError(f'Unexpected sys.exit({code}) during verification')\n"
            "    _ut.main = lambda *a, **k: None\n"
            "    _g = _sys.modules['__main__'].__dict__\n"
            "    try:\n"
            "        _sys.exit = _blocked_exit\n"
            "        _sys.stdout = _io.StringIO()\n"
            "        _g['__name__'] = 'solution_module'\n"
            "        exec(compile(_sol_src, '<solution>', 'exec'), _g)\n"
            "        _g['__name__'] = '__main__'\n"
            "        _before_ids = {\n"
            "            id(v) for v in list(_g.values())\n"
            "            if isinstance(v, type) and issubclass(v, _ut.TestCase)\n"
            "        }\n"
            "        exec(compile(_test_src, '<tests>', 'exec'), _g)\n"
            "        _seen_ids = set()\n"
            "        _classes = []\n"
            "        for _v in list(_g.values()):\n"
            "            if (\n"
            "                isinstance(_v, type)\n"
            "                and issubclass(_v, _ut.TestCase)\n"
            "                and _v is not _ut.TestCase\n"
            "                and id(_v) not in _before_ids\n"
            "                and id(_v) not in _seen_ids\n"
            "            ):\n"
            "                _seen_ids.add(id(_v))\n"
            "                _classes.append(_v)\n"
            "        _suite = _ut.TestSuite()\n"
            "        _loader = _ut.defaultTestLoader\n"
            "        for _cls in _classes:\n"
            "            _suite.addTests(_loader.loadTestsFromTestCase(_cls))\n"
            "        class _Result(_ut.TestResult):\n"
            "            def __init__(self):\n"
            "                super().__init__()\n"
            "                self.passed_ids = []\n"
            "                self.failed_ids = []\n"
            "                self.details = {}\n"
            "            def _tid(self, test):\n"
            "                m = getattr(test, '_testMethodName', None)\n"
            "                return f'{test.__class__.__name__}.{m}' if m else str(test)\n"
            "            def _fmt(self, err):\n"
            "                return ''.join(_tb.format_exception(*err))[-340:]\n"
            "            def addSuccess(self, test):\n"
            "                super().addSuccess(test)\n"
            "                self.passed_ids.append(self._tid(test))\n"
            "            def addFailure(self, test, err):\n"
            "                super().addFailure(test, err)\n"
            "                tid = self._tid(test)\n"
            "                self.failed_ids.append(tid)\n"
            "                if len(self.details) < 6:\n"
            "                    self.details[tid] = self._fmt(err)\n"
            "            def addError(self, test, err):\n"
            "                super().addError(test, err)\n"
            "                tid = self._tid(test)\n"
            "                self.failed_ids.append(tid)\n"
            "                if len(self.details) < 6:\n"
            "                    self.details[tid] = self._fmt(err)\n"
            "            def addSubTest(self, test, subtest, err):\n"
            "                super().addSubTest(test, subtest, err)\n"
            "                if err is not None:\n"
            "                    tid = self._tid(test)\n"
            "                    self.failed_ids.append(tid)\n"
            "                    if len(self.details) < 6:\n"
            "                        self.details[tid] = self._fmt(err)\n"
            "        _res = _Result()\n"
            "        _suite.run(_res)\n"
            "    except BaseException:\n"
            "        _emit_fail({\n"
            "            'status': 'suite_error',\n"
            "            'ran': 0,\n"
            "            'passed': [],\n"
            "            'failed': [],\n"
            "            'details': {'__load__': _tb.format_exc()[-500:]},\n"
            "        })\n"
            "    finally:\n"
            "        _sys.exit = _orig_exit\n"
            "        _sys.stdout = _orig_stdout\n"
            "    _failed_set = set(_res.failed_ids)\n"
            "    _passed_list = sorted(set(_res.passed_ids) - _failed_set)\n"
            "    _failed_list = sorted(_failed_set)\n"
            "    _ran = _res.testsRun\n"
            "    _skipped = len(_res.skipped)\n"
            "    if _ran <= 0 or (_ran - _skipped) <= 0 or (_min_ran > 0 and _ran < _min_ran):\n"
            "        _emit_fail({\n"
            "            'status': 'incomplete_run',\n"
            "            'ran': _ran,\n"
            "            'passed': _passed_list,\n"
            "            'failed': _failed_list,\n"
            "            'details': _res.details,\n"
            "        })\n"
            "    if _failed_list or _res.failures or _res.errors:\n"
            "        _emit_fail({\n"
            "            'status': 'failed',\n"
            "            'ran': _ran,\n"
            "            'passed': _passed_list,\n"
            "            'failed': _failed_list,\n"
            "            'details': _res.details,\n"
            "        })\n"
            "    _orig_exit(0)\n"
            f"_run_verification({solution!r}, {tests!r}, {int(min_ran)})\n"
        )

    def _run_suite(
        self,
        solution: str,
        tests: str,
        expected_tests: list[str],
        min_ran: int = 0,
    ) -> dict:
        if not expected_tests or not self._is_valid_syntax(tests):
            return {
                "status": "invalid_suite",
                "ran": 0,
                "passed": set(),
                "failed": set(),
                "details": {"__suite__": "Test suite has invalid syntax or zero unittest methods."},
            }

        effective_min = max(1, min_ran)
        script = self._build_runner_script(solution, tests, effective_min)
        ok, err_out = run_python_sandbox(script, timeout_sec=10)

        if ok:
            # Runner guarantees exit(0) ONLY when ran >= effective_min, non-skipped > 0, and failed == 0.
            return {
                "status": "passed",
                "ran": max(len(expected_tests), effective_min),
                "passed": set(expected_tests),
                "failed": set(),
                "details": {},
            }

        payload = None
        s_idx = err_out.rfind(self._MARKER_START)
        if s_idx != -1:
            tail = err_out[s_idx + len(self._MARKER_START) :]
            e_idx = tail.find(self._MARKER_END)
            if e_idx != -1:
                try:
                    payload = json.loads(tail[:e_idx])
                except Exception:
                    payload = None

        if not isinstance(payload, dict):
            st = "infra_failure" if self._is_infra(err_out) else "invalid_suite"
            return {
                "status": st,
                "ran": 0,
                "passed": set(),
                "failed": set(),
                "details": {"__sandbox__": err_out[-800:]},
            }

        raw_status = payload.get("status", "invalid_suite")
        ran = int(payload.get("ran", 0) or 0)
        passed = set(payload.get("passed") or [])
        failed = set(payload.get("failed") or [])
        details = payload.get("details") or {}

        if raw_status == "failed" and ran > 0 and failed:
            if details and all(self._is_infra(msg) for msg in details.values()):
                return {
                    "status": "infra_failure",
                    "ran": ran,
                    "passed": passed,
                    "failed": failed,
                    "details": details,
                }
            return {
                "status": "failed",
                "ran": ran,
                "passed": passed,
                "failed": failed,
                "details": details,
            }

        combined_msg = " ".join(str(v) for v in details.values()) + " " + err_out
        st = "infra_failure" if self._is_infra(combined_msg) else "invalid_suite"
        return {
            "status": st,
            "ran": ran,
            "passed": passed,
            "failed": failed,
            "details": details,
        }

    @staticmethod
    def _format_failure_report(res: dict) -> str:
        lines: list[str] = []
        passed = sorted(res.get("passed") or [])
        failed = sorted(res.get("failed") or [])
        details = res.get("details") or {}
        lines.append(f"Tests run: {res.get('ran', 0)}")
        lines.append(f"Passing tests ({len(passed)}): {', '.join(passed) if passed else 'None'}")
        lines.append(f"Failing tests ({len(failed)}): {', '.join(failed) if failed else 'None'}")
        for tid in failed:
            msg = details.get(tid, "")
            if msg:
                lines.append(f"\n--- Failure in {tid} ---\n{msg}")
        return "\n".join(lines)

    @staticmethod
    def _match_test_names(text: str, failed_ids: set[str]) -> set[str]:
        matched: set[str] = set()
        if not text or not failed_ids:
            return matched
        for tid in failed_ids:
            short = tid.split(".")[-1]
            if re.search(rf"\b{re.escape(tid)}\b", text) or re.search(rf"\b{re.escape(short)}\b", text):
                matched.add(tid)
        return matched

    @classmethod
    def _parse_triage(cls, raw: str, failed_ids: set[str]) -> tuple[str, set[str], str]:
        if not raw or not raw.strip():
            return "UNKNOWN", set(), ""
        m = re.search(
            r"\bVERDICT\b\s*[:\-]?\s*[*_`]*\b(SOLUTION_DEFECT|TEST_DEFECT|INFRA_FAILURE|BOTH)\b",
            raw,
            flags=re.IGNORECASE,
        )
        if not m:
            return "UNKNOWN", set(), ""
        verdict = m.group(1).upper()
        remainder = raw[m.end() :].strip()

        confirmed: set[str] = set()
        c_match = re.search(r"\bCONFIRMED_TESTS\b\s*[:\-]?\s*(.*)", remainder, flags=re.IGNORECASE)
        if c_match:
            confirmed = cls._match_test_names(c_match.group(1), failed_ids)
        if not confirmed and verdict in ("SOLUTION_DEFECT", "BOTH"):
            confirmed = cls._match_test_names(remainder, failed_ids)
        if not confirmed and verdict == "SOLUTION_DEFECT":
            confirmed = set(failed_ids)

        return verdict, confirmed, remainder[:1600]

    @staticmethod
    def _should_accept_repair(
        base_res: dict,
        cand_res: dict,
        confirmed_tests: set[str],
    ) -> tuple[bool, str]:
        base_passed: set[str] = base_res["passed"]
        base_failed: set[str] = base_res["failed"]
        base_ran: int = base_res["ran"]

        if cand_res["status"] == "passed":
            return True, "Accepted repair: all verification tests passed with zero regressions."

        if cand_res["status"] != "failed":
            return False, f"Rejected repair: inconclusive verification status '{cand_res['status']}'."

        cand_passed: set[str] = cand_res["passed"]
        cand_failed: set[str] = cand_res["failed"]
        cand_ran: int = cand_res["ran"]

        if cand_ran < base_ran:
            return False, f"Rejected repair: executed fewer tests ({cand_ran} < {base_ran})."

        regressed = base_passed - cand_passed
        if regressed:
            return False, f"Rejected repair: regressed on previously passing tests {sorted(regressed)}."

        if len(cand_failed) >= len(base_failed) or len(cand_passed) <= len(base_passed):
            return False, "Rejected repair: did not strictly improve verified test outcomes."

        if confirmed_tests:
            resolved_confirmed = confirmed_tests & cand_passed
            if not resolved_confirmed:
                return False, "Rejected repair: did not resolve any confirmed defect."
            return (
                True,
                f"Accepted repair: resolved confirmed defect(s) {sorted(resolved_confirmed)} with zero regressions.",
            )

        resolved_any = base_failed & cand_passed
        if not resolved_any:
            return False, "Rejected repair: no previously failing test was resolved."
        return True, f"Accepted repair: resolved {sorted(resolved_any)} with zero regressions."

    def _gen(self, client: GemmaClient, prompt: str, trace: TaskTrace, max_output_tokens: int = 8192) -> str:
        if trace.turns_used >= self.MAX_CALLS:
            return ""
        trace.turns_used += 1
        return client.generate(prompt, usage=trace.usage, max_output_tokens=max_output_tokens)

    def _build_draft_prompt(self, spec: str, libs: list[str], lib_info: str) -> str:
        api_block = f"API REFERENCE:\n{lib_info}\n\n" if lib_info else ""
        return (
            "Write a complete, self-contained Python solution (with all imports) for the task.\n"
            "Requirements:\n"
            "- Preserve the exact starter imports, constants, function name, parameters, and defaults.\n"
            "- Match exact input types, return types/structures, column names, titles, labels, and conventions.\n"
            "- Raise ONLY exceptions explicitly requested by the specification; do not invent extra restrictions or unrequested outputs.\n"
            f"Libraries: {libs}\n{api_block}"
            f"TASK:\n{spec}\n\n"
            "Return ONLY one ```python ... ``` block."
        )

    def _build_test_prompt(self, spec: str, libs: list[str], lib_info: str) -> str:
        api_block = f"API REFERENCE:\n{lib_info}\n\n" if lib_info else ""
        return (
            "Write an independent unittest verification suite using ONLY the specification below.\n"
            "Define ONE unittest.TestCase subclass with 4-6 concise, independent test_* methods.\n"
            "Rules:\n"
            "- Each test_* method should verify one distinct, explicitly stated requirement (return types/structure, values, exact labels/keys, boundary behavior, or explicitly required exceptions).\n"
            "- Do NOT invent unstated constraints, unstated exceptions, or exact random values without deterministic seeds.\n"
            "- Import any libraries needed by the test code itself; assume target functions and starter constants are already in global scope.\n"
            "- Use tempfile.TemporaryDirectory() for filesystem tests and unittest.mock for external network/subprocess/system calls.\n"
            "- Do NOT call unittest.main().\n"
            f"Libraries: {libs}\n{api_block}"
            f"SPECIFICATION:\n{spec}\n\n"
            "Return ONLY one ```python ... ``` block."
        )

    def _build_load_repair_prompt(self, spec: str, lib_info: str, draft: str, errors: list[str]) -> str:
        err_text = "\n".join(f"- {e}" for e in errors)
        api_block = f"AVAILABLE APIs:\n{lib_info}\n\n" if lib_info else ""
        return (
            "The Python draft below failed syntax, signature, or module-load validation.\n"
            "Make ONLY the minimal edit required to fix these validation errors while preserving the original logic.\n"
            "Return ONLY one complete ```python ... ``` block.\n\n"
            f"SPECIFICATION:\n{spec}\n\n{api_block}"
            f"ORIGINAL DRAFT:\n```python\n{draft}\n```\n\n"
            f"VALIDATION ERRORS:\n{err_text}\n"
        )

    def _build_triage_prompt(self, spec: str, draft: str, tests: str, base_res: dict) -> str:
        report = self._format_failure_report(base_res)
        return (
            "Audit the test failures strictly against the original specification.\n"
            "Treat the tests as potentially flawed or over-specified. Default to TEST_DEFECT when evidence is ambiguous.\n\n"
            "Output format:\n"
            "Line 1 MUST be one of:\n"
            "VERDICT: SOLUTION_DEFECT\n"
            "VERDICT: TEST_DEFECT\n"
            "VERDICT: INFRA_FAILURE\n"
            "VERDICT: BOTH\n"
            "If VERDICT is SOLUTION_DEFECT or BOTH:\n"
            "Line 2 MUST be: CONFIRMED_TESTS: <comma-separated exact failing test names that reflect genuine spec violations>\n"
            "Then concisely list ONLY the confirmed specification defects in the solution.\n\n"
            f"SPECIFICATION:\n{spec}\n\n"
            f"CURRENT DRAFT:\n```python\n{draft}\n```\n\n"
            f"TESTS:\n```python\n{tests}\n```\n\n"
            f"VERIFICATION REPORT:\n{report}\n"
        )

    def _build_minimal_repair_prompt(
        self,
        spec: str,
        lib_info: str,
        draft: str,
        base_res: dict,
        diagnosis: str,
    ) -> str:
        passing = sorted(base_res.get("passed") or [])
        passing_line = ", ".join(passing) if passing else "None"
        api_block = f"AVAILABLE APIs:\n{lib_info}\n\n" if lib_info else ""
        return (
            "Make ONLY minimal, targeted modifications to the ORIGINAL DRAFT to fix the confirmed specification defects below.\n"
            "Rules:\n"
            "- Preserve all working parts of the original draft, exact function signature, defaults, and starter constants.\n"
            "- Do NOT break any requirement already satisfied by the passing tests.\n"
            "- Do NOT rewrite working code for style or add unrequested exceptions/checks.\n"
            "Return ONLY one complete ```python ... ``` block.\n\n"
            f"SPECIFICATION:\n{spec}\n\n{api_block}"
            f"ORIGINAL DRAFT:\n```python\n{draft}\n```\n\n"
            f"PASSING TESTS (MUST KEEP PASSING): {passing_line}\n\n"
            f"CONFIRMED DEFECTS TO FIX:\n{diagnosis}\n"
        )

    def _triage_and_minimal_repair(
        self,
        client: GemmaClient,
        trace: TaskTrace,
        spec: str,
        lib_info: str,
        draft: str,
        tests: str,
        expected_tests: list[str],
        base_res: dict,
        contract: dict,
        required_constants: list[str],
    ) -> str:
        report = self._format_failure_report(base_res)
        prompt = (
            "Compare the test failures strictly against the original specification.\n"
            "Treat the tests as potentially flawed. If failures are due to wrong/over-specified tests or environment issues, reply ONLY:\n"
            "VERDICT: NO_REPAIR\n"
            "If there is an indisputable specification defect in the solution, reply:\n"
            "VERDICT: REPAIR\n"
            "CONFIRMED_TESTS: <comma-separated exact failing test names reflecting genuine spec violations>\n"
            "followed by ONE complete ```python ... ``` block with ONLY minimal modifications to the ORIGINAL DRAFT, "
            "preserving all working logic and all passing tests.\n\n"
            f"SPECIFICATION:\n{spec}\n\n"
            f"AVAILABLE APIs:\n{lib_info}\n\n"
            f"ORIGINAL DRAFT:\n```python\n{draft}\n```\n\n"
            f"TESTS:\n```python\n{tests}\n```\n\n"
            f"VERIFICATION REPORT:\n{report}\n"
        )
        raw = self._gen(client, prompt, trace)
        if not raw:
            return draft
        m = re.search(r"\bVERDICT\b\s*[:\-]?\s*[*_`]*\b(NO_REPAIR|REPAIR)\b", raw, flags=re.IGNORECASE)
        if not m or m.group(1).upper() != "REPAIR":
            return draft

        confirmed = set()
        c_match = re.search(r"\bCONFIRMED_TESTS\b\s*[:\-]?\s*(.*)", raw, flags=re.IGNORECASE)
        if c_match:
            confirmed = self._match_test_names(c_match.group(1), base_res["failed"])

        expected_func = contract["sig"]["name"] if contract.get("sig") else None
        cand = self._select_code(raw, expected_func)
        val_errs = self._validate_solution(cand, contract, required_constants)
        if val_errs:
            trace.error_history.append(f"Rejected repair (validation): {'; '.join(val_errs)[:300]}")
            return draft

        cand_res = self._run_suite(cand, tests, expected_tests, min_ran=base_res["ran"])
        accepted, reason = self._should_accept_repair(base_res, cand_res, confirmed)
        if not accepted:
            trace.error_history.append(reason)
            return draft
        return cand

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="RegressionAwareVerifyHarness",
        )
        spec = self._clean_instruction(row.instruction_prompt)
        libs = parse_libs_field(row.libs) or []
        try:
            lib_info = (introspect_libs(row.libs, row.instruction_prompt) or "")[:2000]
        except Exception:
            lib_info = ""

        contract = self._extract_starter_contract(spec)
        expected_func = contract["sig"]["name"] if contract.get("sig") else None

        # Call 1: Generate the original draft.
        draft_prompt = self._build_draft_prompt(spec, libs, lib_info)
        original_draft = self._select_code(self._gen(client, draft_prompt, trace), expected_func)
        working_draft = original_draft

        # Validate syntax, starter signature, and clean module loading.
        draft_errors = self._validate_solution(working_draft, contract)
        if draft_errors:
            trace.error_history.extend(draft_errors)
            load_prompt = self._build_load_repair_prompt(spec, lib_info, working_draft, draft_errors)
            cand_raw = self._gen(client, load_prompt, trace)
            if cand_raw:
                cand = self._select_code(cand_raw, expected_func)
                cand_errors = self._validate_solution(cand, contract)
                if not cand_errors:
                    working_draft = cand
                    draft_errors = []
                else:
                    trace.error_history.extend(cand_errors)
                    if not self._is_valid_syntax(working_draft) and self._is_valid_syntax(cand):
                        working_draft = cand

        # If the draft still cannot load cleanly, stop rather than running meaningless tests.
        if draft_errors:
            trace.final_solution = working_draft
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        required_constants = self._defined_constants(working_draft, contract.get("constants") or [])

        # Generate independent specification-based tests (Call 2, or Call 3 after load repair).
        test_prompt = self._build_test_prompt(spec, libs, lib_info)
        tests = self._select_test_code(self._gen(client, test_prompt, trace))
        expected_tests = self._extract_test_names(tests)
        base_res = self._run_suite(working_draft, tests, expected_tests)

        # If the test suite itself failed to run cleanly, regenerate it once if budget allows.
        if base_res["status"] == "invalid_suite":
            err_hint = " ".join(str(v) for v in (base_res.get("details") or {}).values())[:350]
            trace.error_history.append(f"Initial test suite invalid: {err_hint}")
            if trace.turns_used < self.MAX_CALLS:
                regen_prompt = (
                    f"{test_prompt}\n\n"
                    f"The previous test suite failed to execute cleanly ({err_hint}). "
                    "Produce a valid, minimal unittest.TestCase subclass."
                )
                tests = self._select_test_code(self._gen(client, regen_prompt, trace))
                expected_tests = self._extract_test_names(tests)
                base_res = self._run_suite(working_draft, tests, expected_tests)
                if base_res["status"] == "invalid_suite":
                    trace.error_history.append("Regenerated test suite invalid; preserving original draft.")

        # Preserve original draft when tests pass, infra fails, or verification is inconclusive.
        if base_res["status"] != "failed":
            if base_res["status"] == "infra_failure":
                trace.error_history.append("Verification hit infrastructure/timeout failure; preserving draft.")
            trace.final_solution = working_draft
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        trace.error_history.append(
            f"Verification failed ({len(base_res['failed'])}/{base_res['ran']}): {sorted(base_res['failed'])}"
        )

        remaining = self.MAX_CALLS - trace.turns_used
        if remaining >= 2:
            # Call 3: Triage failures strictly against the specification.
            triage_prompt = self._build_triage_prompt(spec, working_draft, tests, base_res)
            triage_raw = self._gen(client, triage_prompt, trace, max_output_tokens=1024)
            verdict, confirmed_tests, diagnosis = self._parse_triage(triage_raw, base_res["failed"])

            if verdict in ("SOLUTION_DEFECT", "BOTH") and diagnosis.strip():
                # Call 4: Generate minimal targeted repair and gate on zero regressions.
                repair_prompt = self._build_minimal_repair_prompt(
                    spec, lib_info, working_draft, base_res, diagnosis
                )
                cand_raw = self._gen(client, repair_prompt, trace)
                if cand_raw:
                    cand = self._select_code(cand_raw, expected_func)
                    val_errs = self._validate_solution(cand, contract, required_constants)
                    if val_errs:
                        trace.error_history.append(
                            f"Rejected repair (validation): {'; '.join(val_errs)[:300]}"
                        )
                    else:
                        cand_res = self._run_suite(cand, tests, expected_tests, min_ran=base_res["ran"])
                        accepted, reason = self._should_accept_repair(base_res, cand_res, confirmed_tests)
                        if accepted:
                            working_draft = cand
                        else:
                            trace.error_history.append(reason)
            else:
                trace.error_history.append(
                    f"Triage verdict '{verdict}'; preserving original draft."
                )
        elif remaining == 1:
            working_draft = self._triage_and_minimal_repair(
                client,
                trace,
                spec,
                lib_info,
                working_draft,
                tests,
                expected_tests,
                base_res,
                contract,
                required_constants,
            )

        trace.final_solution = working_draft
        trace.latency_sec = round(time.time() - t0, 2)
        return trace