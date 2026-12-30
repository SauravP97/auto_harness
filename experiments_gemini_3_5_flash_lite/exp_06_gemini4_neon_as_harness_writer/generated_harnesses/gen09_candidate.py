import ast
import re
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FORBIDDEN_TEST_IMPORTS = frozenset({"pytest", "nose", "nose2", "hypothesis"})

_VERIFICATION_RUNNER_BODY = r"""
import os
import sys
import tempfile
import traceback
import types
import unittest
import warnings

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

_sol_lines = _sol_src.splitlines()
_test_lines = _test_src.splitlines()


def _clip(text, limit=180):
    text = " ".join(str(text).split())
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def _get_src_line(lines, lineno):
    if 1 <= lineno <= len(lines):
        return _clip(lines[lineno - 1].strip(), 95)
    return ""


def _format_val(val):
    tname = type(val).__name__
    mod = getattr(type(val), "__module__", "")
    if "unittest.mock" in mod:
        return tname
    try:
        if tname == "DataFrame" and hasattr(val, "shape") and hasattr(val, "dtypes"):
            shape = val.shape
            if isinstance(shape, tuple):
                cols = list(val.columns)[:5]
                dtypes = {str(k): str(v) for k, v in list(val.dtypes.items())[:5]}
                return f"DataFrame(shape={shape}, cols={cols}, dtypes={dtypes})"
        if hasattr(val, "shape") and hasattr(val, "dtype"):
            shape = val.shape
            if isinstance(shape, tuple):
                return f"{tname}(shape={shape}, dtype={val.dtype})"
    except Exception:
        pass
    try:
        return _clip(repr(val), 55)
    except Exception:
        return f"<{tname}>"


def _extract_frame_locals(frame, max_vars=5, max_len=190):
    if frame is None:
        return ""
    parts = []
    for k, v in list(frame.f_locals.items()):
        if (
            k == "self"
            or k.startswith("__")
            or callable(v)
            or isinstance(v, (types.ModuleType, type))
        ):
            continue
        parts.append(f"{k}={_format_val(v)}")
        if len(parts) >= max_vars:
            break
    if not parts:
        return ""
    return _clip("; ".join(parts), max_len)


def _find_innermost_frame(exc, target_filename):
    tb = exc.__traceback__
    matched = None
    last_tb = None
    while tb is not None:
        last_tb = tb
        if tb.tb_frame.f_code.co_filename == target_filename:
            matched = tb
        tb = tb.tb_next
    return matched, last_tb


def _classify_exception(exc):
    frames = traceback.extract_tb(exc.__traceback__)
    if any(f.filename == "<solution>" for f in frames):
        return "SOLUTION_CRASH"
    if isinstance(exc, AssertionError):
        return "ASSERTION_FAIL"
    if isinstance(
        exc,
        (NameError, ImportError, ModuleNotFoundError, SyntaxError, UnboundLocalError),
    ):
        return "TEST_BUG"
    return "ASSERTION_FAIL"


def _format_compact_failure(cat, label, exc, include_locals=True):
    exc_name = type(exc).__name__
    exc_msg = _clip(str(exc), 150)
    exc_desc = f"{exc_name}: {exc_msg}" if exc_msg else exc_name

    if cat == "SOLUTION_CRASH":
        target_tb, last_tb = _find_innermost_frame(exc, "<solution>")
        src_lines = _sol_lines
        loc_prefix = "SOLUTION_LOCALS"
    else:
        target_tb, last_tb = _find_innermost_frame(exc, "<tests>")
        src_lines = _test_lines
        loc_prefix = "TEST_LOCALS"

    loc_part = ""
    if target_tb is not None:
        fn_name = target_tb.tb_frame.f_code.co_name
        lineno = target_tb.tb_lineno
        code_line = _get_src_line(src_lines, lineno)
        fname = target_tb.tb_frame.f_code.co_filename
        loc_part = f"{fname}:{lineno} in {fn_name}: `{code_line}`"
        if (
            cat == "SOLUTION_CRASH"
            and last_tb is not None
            and last_tb is not target_tb
            and last_tb.tb_frame.f_code.co_filename not in ("<solution>", "<tests>")
        ):
            lib_file = os.path.basename(last_tb.tb_frame.f_code.co_filename)
            loc_part += f" -> {lib_file}:{last_tb.tb_lineno}"

    header = f"[{cat}] {label}"
    if loc_part:
        header += f" | {loc_part}"
    header += f" | {exc_desc}"
    lines = [_clip(header, 230)]

    if include_locals and target_tb is not None:
        loc_str = _extract_frame_locals(target_tb.tb_frame)
        if loc_str:
            lines.append(f"  {loc_prefix}: {loc_str}")
    return lines


_sol_ns = {"__name__": "__solution__"}
exec(compile(_sol_src, "<solution>", "exec"), _sol_ns)

_test_ns = {"__name__": "__tests__"}
for _k, _v in _sol_ns.items():
    if not _k.startswith("__"):
        _test_ns[_k] = _v

try:
    exec(compile(_test_src, "<tests>", "exec"), _test_ns)
except Exception as _load_exc:
    _err_msg = _clip(f"{type(_load_exc).__name__}: {_load_exc}", 220)
    sys.stderr.write(f"TEST_SUITE_LOAD_ERROR: {_err_msg}\n")
    sys.exit(1)

_cases = []
for _name, _obj in list(_test_ns.items()):
    if (
        _name not in _sol_ns
        and isinstance(_obj, type)
        and issubclass(_obj, unittest.TestCase)
        and _obj is not unittest.TestCase
        and getattr(_obj, "__module__", None) != "unittest.case"
    ):
        for _m in sorted(dir(_obj)):
            if _m.startswith("test_") and callable(getattr(_obj, _m)):
                _cases.append((f"{_name}.{_m}", "method", _obj, _m))

if not _cases:
    for _name, _obj in list(_test_ns.items()):
        if _name.startswith("test_") and callable(_obj) and _name not in _sol_ns:
            _cases.append((_name, "func", _obj, None))

if len(_cases) < _min_tests:
    sys.stderr.write(f"TEST_SUITE_LOAD_ERROR: Insufficient tests loaded ({len(_cases)})\n")
    sys.exit(1)

_executed = 0
_passed = 0
_solution_crashes = 0
_assertion_fails = 0
_test_bugs = 0
_setup_fails = 0
_failure_records = []
_orig_cwd = os.getcwd()

for _label, _kind, _target, _mname in _cases:
    with tempfile.TemporaryDirectory() as _td:
        os.chdir(_td)
        _inst = None
        _ran_setup_class = False
        _ran_setup = False
        try:
            if _kind == "method":
                try:
                    _target.setUpClass()
                    _ran_setup_class = True
                    _inst = _target(_mname)
                    _inst.setUp()
                    _ran_setup = True
                except unittest.SkipTest:
                    continue
                except Exception as _exc:
                    _setup_fails += 1
                    _failure_records.append((3, "TEST_SETUP_FAIL", _label, _exc))
                    continue
                try:
                    getattr(_inst, _mname)()
                    _executed += 1
                    _passed += 1
                except unittest.SkipTest:
                    continue
                except Exception as _exc:
                    _executed += 1
                    _cat = _classify_exception(_exc)
                    if _cat == "SOLUTION_CRASH":
                        _solution_crashes += 1
                        _prio = 0
                    elif _cat == "ASSERTION_FAIL":
                        _assertion_fails += 1
                        _prio = 1
                    else:
                        _test_bugs += 1
                        _prio = 2
                    _failure_records.append((_prio, _cat, _label, _exc))
            else:
                try:
                    _target()
                    _executed += 1
                    _passed += 1
                except unittest.SkipTest:
                    continue
                except Exception as _exc:
                    _executed += 1
                    _cat = _classify_exception(_exc)
                    if _cat == "SOLUTION_CRASH":
                        _solution_crashes += 1
                        _prio = 0
                    elif _cat == "ASSERTION_FAIL":
                        _assertion_fails += 1
                        _prio = 1
                    else:
                        _test_bugs += 1
                        _prio = 2
                    _failure_records.append((_prio, _cat, _label, _exc))
        finally:
            if _inst is not None:
                if _ran_setup:
                    try:
                        _inst.tearDown()
                    except Exception:
                        pass
                try:
                    _inst.doCleanups()
                except Exception:
                    pass
            if _kind == "method" and _ran_setup_class:
                try:
                    _target.tearDownClass()
                except Exception:
                    pass
                try:
                    _target.doClassCleanups()
                except Exception:
                    pass
            os.chdir(_orig_cwd)
            if "matplotlib.pyplot" in sys.modules:
                try:
                    sys.modules["matplotlib.pyplot"].close("all")
                except Exception:
                    pass

if _executed == 0:
    _lines = []
    for _prio, _cat, _label, _exc in _failure_records[:2]:
        _lines.extend(_format_compact_failure(_cat, _label, _exc, include_locals=False))
    _lines.append(f"TEST_SUITE_LOAD_ERROR: No tests executed (setup_fails={_setup_fails})")
    sys.stderr.write("\n".join(_lines) + "\n")
    sys.exit(1)

if _failure_records:
    _failure_records.sort(key=lambda item: item[0])
    _out_lines = []
    for _idx, (_prio, _cat, _label, _exc) in enumerate(_failure_records[:3]):
        _out_lines.extend(
            _format_compact_failure(_cat, _label, _exc, include_locals=(_idx < 2))
        )
    _summary = (
        f"VERIFICATION_SUMMARY: passed={_passed} executed={_executed} "
        f"total={len(_cases)} solution_crashes={_solution_crashes} "
        f"assertion_fails={_assertion_fails} test_bugs={_test_bugs} "
        f"setup_fails={_setup_fails}"
    )
    _out_lines.append(_summary)
    sys.stderr.write("\n".join(_out_lines) + "\n")
    sys.exit(1)

if _executed < _min_tests or _passed != _executed:
    sys.stderr.write(
        f"TEST_SUITE_LOAD_ERROR: Incomplete verification executed={_executed} passed={_passed}\n"
    )
    sys.exit(1)
"""


class DifferentialVerificationHarness(AgenticHarness):
    """Black-box verification with independent differential candidate testing.

    Primary intervention:
    Break both confirmation-biased self-critique (`VERIFIED_OK`) and
    draft-anchored white-box test generation when an initial draft passes its
    black-box suite by pairing an independent, spec-hardened second candidate
    with execution-grounded differential testing:
    1. Generate a clean initial draft S1 (Call 1) and run a free load check.
    2. Generate an independent black-box stdlib `unittest` suite T1 (Call 2),
       blind to S1, and execute S1 against T1.
    3. Branch adaptively:
       - If S1 fails T1: run failure-class-gated, monotonic regression-safe
         repair (Calls 3-4) with lazy installed-library introspection.
       - If S1 passes T1: generate an independent, spec-hardened candidate S2
         (Call 3) BLIND to S1, equipped with installed library signatures and
         strict contract/boundary/starter-import generality. Verify S2 on load
         and T1 in the sandbox for free; if S2 fails T1 or is AST-equivalent
         to S1, keep S1 at 3 calls. Otherwise invoke Call 4 to generate a
         focused differential `unittest` suite T_diff comparing behavioral
         divergences between S1 and S2 against the specification, execute BOTH
         candidates on T_diff, and switch to S2 ONLY if S2 demonstrably beats
         S1 without infra errors (preserving S1 on ties or regressions).
    """

    MAX_CALLS = 4
    SANDBOX_TIMEOUT_SEC = 15

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="DifferentialVerificationHarness",
        )
        calls_used = 0
        target_func = self._extract_target_func(row.instruction_prompt)
        api_block_cache: list[str | None] = [None]

        def call_model(prompt: str) -> str:
            nonlocal calls_used
            if calls_used >= self.MAX_CALLS:
                return ""
            calls_used += 1
            return client.generate(prompt, usage=trace.usage)

        def get_api_block() -> str:
            if api_block_cache[0] is None:
                api_block_cache[0] = self._build_api_block(row)
            return api_block_cache[0]

        def finish(solution: str) -> TaskTrace:
            trace.final_solution = solution
            trace.turns_used = calls_used
            trace.latency_sec = round(time.time() - t0, 2)
            return trace

        # Step 1: Clean, minimal initial draft (S1)
        raw_draft = call_model(self._build_draft_prompt(row.instruction_prompt))
        best_solution = self._extract_solution_code(raw_draft, target_func)

        # Step 2: Free syntax / import / entrypoint load check
        load_ok, load_err = self._check_load(best_solution, target_func)
        if not load_ok:
            clean_load_err = self._clean_error(load_err)
            trace.error_history.append(f"[load_check] {clean_load_err[:800]}")
            if calls_used < self.MAX_CALLS:
                raw_fix = call_model(
                    self._build_load_repair_prompt(
                        row.instruction_prompt,
                        best_solution,
                        clean_load_err,
                        get_api_block(),
                    )
                )
                fixed = self._extract_solution_code(raw_fix, target_func)
                if fixed:
                    fixed_ok, fixed_err = self._check_load(fixed, target_func)
                    if fixed_ok:
                        best_solution = fixed
                        load_ok = True
                    else:
                        trace.error_history.append(
                            f"[load_repair] {self._clean_error(fixed_err)[:800]}"
                        )
                        if not best_solution:
                            best_solution = fixed

        if not load_ok or calls_used >= self.MAX_CALLS:
            return finish(best_solution)

        # Step 3: Independent black-box stdlib unittest suite (T1)
        raw_t1 = call_model(
            self._build_blackbox_test_prompt(row.instruction_prompt, target_func)
        )
        t1_code = extract_python_code(raw_t1).strip()
        t1_valid, t1_total, t1_invalid_reason = self._validate_test_code(
            t1_code, target_func, min_tests=2
        )
        if not t1_valid:
            trace.error_history.append(f"[t1_gen_invalid] {t1_invalid_reason}")
            return finish(best_solution)

        # Step 4: Execute S1 against T1
        t1_ok, t1_raw_err = self._run_verification(best_solution, t1_code, min_tests=2)

        # Branch A: S1 passed T1 -> independent differential candidate (Call 3)
        # + execution-grounded discriminating test (Call 4)
        if t1_ok:
            if calls_used >= self.MAX_CALLS:
                return finish(best_solution)

            raw_alt = call_model(
                self._build_independent_hardened_prompt(
                    row.instruction_prompt,
                    get_api_block(),
                )
            )
            alt_solution = self._extract_solution_code(raw_alt, target_func)
            if not alt_solution or self._is_ast_equivalent(best_solution, alt_solution):
                return finish(best_solution)

            alt_load_ok, alt_load_err = self._check_load(alt_solution, target_func)
            if not alt_load_ok:
                trace.error_history.append(
                    f"[alt_load_fail] {self._clean_error(alt_load_err)[:800]}"
                )
                return finish(best_solution)

            # Free regression gate: S2 must pass 100% of T1
            alt_t1_ok, alt_t1_err = self._run_verification(
                alt_solution, t1_code, min_tests=2
            )
            if not alt_t1_ok:
                trace.error_history.append(
                    f"[alt_t1_fail] {self._clean_error(alt_t1_err)[:800]}"
                )
                return finish(best_solution)

            if calls_used >= self.MAX_CALLS:
                return finish(best_solution)

            # Call 4: Generate differential tests targeting behavioral divergences
            raw_diff = call_model(
                self._build_differential_test_prompt(
                    row.instruction_prompt,
                    best_solution,
                    alt_solution,
                    target_func,
                    get_api_block(),
                )
            )
            if self._is_equivalent_response(raw_diff):
                return finish(best_solution)

            diff_code = extract_python_code(raw_diff).strip()
            diff_valid, diff_total, diff_invalid_reason = self._validate_test_code(
                diff_code, target_func, min_tests=1
            )
            if not diff_valid:
                trace.error_history.append(f"[diff_gen_invalid] {diff_invalid_reason}")
                return finish(best_solution)

            # Execute BOTH S1 and S2 on T_diff in the sandbox
            s1_ok, s1_raw_err = self._run_verification(
                best_solution, diff_code, min_tests=1
            )
            s2_ok, s2_raw_err = self._run_verification(
                alt_solution, diff_code, min_tests=1
            )

            s1_err = self._clean_error(s1_raw_err)
            s2_err = self._clean_error(s2_raw_err)

            if not s1_ok:
                s1_class = self._classify_run_failure(s1_err)
                if s1_class == "test_infra":
                    trace.error_history.append(f"[diff_s1_infra] {s1_err[:800]}")
                    return finish(best_solution)
            else:
                s1_class = "pass"

            if not s2_ok:
                s2_class = self._classify_run_failure(s2_err)
                if s2_class == "test_infra":
                    trace.error_history.append(f"[diff_s2_infra] {s2_err[:800]}")
                    return finish(best_solution)
            else:
                s2_class = "pass"

            # Decision rule: strictly preserve S1 unless S2 demonstrably beats S1
            if s2_ok and not s1_ok:
                trace.error_history.append(
                    f"[diff_select_s2:{s1_class}] {s1_err[:900]}"
                )
                return finish(alt_solution)

            if not s1_ok and not s2_ok:
                s1_score = self._score_result(True, False, s1_err, diff_total)
                s2_score = self._score_result(True, False, s2_err, diff_total)
                trace.error_history.append(
                    f"[diff_both_fail:s1={s1_class},s2={s2_class}] s1={s1_err[:450]} | s2={s2_err[:450]}"
                )
                # Only switch when S1 crashed/timed out and S2 strictly reduced crashes
                if s1_class == "objective" and s2_score > s1_score and s2_score[3] > s1_score[3]:
                    return finish(alt_solution)
                return finish(best_solution)

            if s1_ok and not s2_ok:
                trace.error_history.append(
                    f"[diff_keep_s1:{s2_class}] {s2_err[:900]}"
                )

            return finish(best_solution)

        # Branch B: S1 failed T1 -> failure-class-gated monotonic repair (Calls 3-4)
        t1_err = self._clean_error(t1_raw_err)
        failure_class = self._classify_run_failure(t1_err)
        if failure_class == "test_infra":
            trace.error_history.append(f"[t1_infra_error] {t1_err[:1000]}")
            return finish(best_solution)

        trace.error_history.append(f"[verify_draft:{failure_class}] {t1_err[:1000]}")
        best_score = self._score_result(True, False, t1_err, t1_total)
        current_solution = best_solution
        current_err = t1_err
        current_class = failure_class

        max_repair_calls = (
            self.MAX_CALLS - calls_used if current_class == "objective" else 1
        )
        repair_attempts = 0

        while calls_used < self.MAX_CALLS and repair_attempts < max_repair_calls:
            repair_attempts += 1
            raw_repair = call_model(
                self._build_repair_prompt(
                    row.instruction_prompt,
                    current_solution,
                    t1_code,
                    current_err,
                    get_api_block(),
                    is_objective=(current_class == "objective"),
                )
            )
            if self._is_keep_solution(raw_repair):
                break

            candidate = self._extract_solution_code(raw_repair, target_func)
            if not candidate or candidate == current_solution:
                break

            cand_load_ok, cand_load_err = self._check_load(candidate, target_func)
            if not cand_load_ok:
                clean_cand_load_err = self._clean_error(cand_load_err)
                trace.error_history.append(
                    f"[repair_load_fail_call{calls_used}] {clean_cand_load_err[:800]}"
                )
                current_solution = candidate
                current_err = clean_cand_load_err
                current_class = "objective"
                continue

            cand_ok, cand_raw_err = self._run_verification(
                candidate, t1_code, min_tests=2
            )
            cand_err = self._clean_error(cand_raw_err)
            if not cand_ok:
                cand_class = self._classify_run_failure(cand_err)
                if cand_class == "test_infra":
                    trace.error_history.append(
                        f"[repair_test_infra_call{calls_used}] {cand_err[:800]}"
                    )
                    break
            else:
                cand_class = "pass"

            cand_score = self._score_result(True, cand_ok, cand_err, t1_total)
            if cand_score > best_score:
                best_solution = candidate
                best_score = cand_score

            if cand_ok:
                break

            trace.error_history.append(
                f"[repair_verify_fail_call{calls_used}:{cand_class}] {cand_err[:1000]}"
            )
            current_solution = candidate
            current_err = cand_err
            current_class = cand_class

            if (
                current_class == "assertion_only"
                and best_score[2] == 1
                and repair_attempts >= 1
            ):
                break

        return finish(best_solution)

    @staticmethod
    def _clean_error(err: str) -> str:
        return _ANSI_RE.sub("", err or "").strip()

    @staticmethod
    def _extract_target_func(instruction_prompt: str) -> str | None:
        top_level = re.findall(
            r"^def\s+([A-Za-z_]\w*)\s*\(", instruction_prompt, re.MULTILINE
        )
        if top_level:
            return top_level[-1]
        matches = re.findall(
            r"^\s*def\s+([A-Za-z_]\w*)\s*\(", instruction_prompt, re.MULTILINE
        )
        return matches[-1] if matches else None

    @staticmethod
    def _extract_solution_code(raw: str, target_func: str | None) -> str:
        if not raw:
            return ""
        blocks = [m.strip() for m in _FENCED_PY_RE.findall(raw) if m.strip()]
        if blocks:
            if target_func:
                fn_pat = re.compile(
                    rf"^\s*def\s+{re.escape(target_func)}\s*\(", re.MULTILINE
                )
                for block in reversed(blocks):
                    if fn_pat.search(block):
                        return block
            return blocks[-1]
        return extract_python_code(raw).strip()

    @staticmethod
    def _strip_docstrings(tree: ast.AST) -> ast.AST:
        for node in ast.walk(tree):
            if isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body = node.body[1:]
        return tree

    @classmethod
    def _is_ast_equivalent(cls, code_a: str, code_b: str) -> bool:
        if code_a.strip() == code_b.strip():
            return True
        try:
            tree_a = cls._strip_docstrings(ast.parse(code_a))
            tree_b = cls._strip_docstrings(ast.parse(code_b))
            return ast.dump(tree_a, include_attributes=False) == ast.dump(
                tree_b, include_attributes=False
            )
        except SyntaxError:
            return False

    @staticmethod
    def _build_api_block(row: DataSetRow) -> str:
        libs = parse_libs_field(row.libs)
        if not libs:
            return ""
        try:
            info = introspect_libs(row.libs, row.instruction_prompt)
        except Exception:
            return ""
        info = (info or "").strip()
        if not info:
            return ""
        if len(info) > 2500:
            info = info[:2500] + "\n... [truncated]"
        return (
            "INSTALLED LIBRARY SIGNATURES (ACTUAL RUNTIME ENVIRONMENT):\n"
            f"```\n{info}\n```\n\n"
        )

    @staticmethod
    def _build_draft_prompt(instruction_prompt: str) -> str:
        return (
            "Write a complete, self-contained Python solution (with all required imports) for the task below.\n"
            "Carefully satisfy every requirement, parameter type, return type, and documented exception in the specification.\n"
            "Return ONLY one ```python ... ``` code block.\n\n"
            f"{instruction_prompt}\n"
        )

    @staticmethod
    def _build_independent_hardened_prompt(
        instruction_prompt: str, api_block: str
    ) -> str:
        return (
            "Write a complete, self-contained, production-grade Python solution for the task below.\n"
            "Pay strict attention to the exact wording of the specification, the starter imports/signature, and the installed library signatures:\n"
            "1. Input types and formats: Derive expected parameter types from BOTH the specification wording (e.g., epoch/numeric vs datetime/string) and the starter imports (do NOT require a library type absent from the starter imports). When an input's representation or string/date/step format is left flexible, support the primary specification-implied representation AND gracefully handle other common valid representations.\n"
            "2. Boundary, degenerate, and scaling inputs: Handle empty collections/DataFrames/texts, zero or single-element inputs, all-filtered/degenerate inputs, and arbitrary valid counts without arbitrary hardcoded caps or runtime crashes.\n"
            "3. Exact specification fidelity and minimal external coupling: Satisfy every explicit Note, formula, label, title, structure, return type/arity, and documented exception literally. Do NOT add unrequested extra rows/artifacts, premature rounding, or unnecessary defensive pre-checks/extra method calls on external or mocked I/O, archive, or HTTP objects.\n"
            "4. Runtime API safety: Ensure all library calls and dtype checks strictly match the installed library signatures.\n\n"
            "Return ONLY one ```python ... ``` code block.\n\n"
            f"{api_block}"
            f"TASK SPECIFICATION:\n{instruction_prompt}\n"
        )

    @staticmethod
    def _build_blackbox_test_prompt(
        instruction_prompt: str, target_func: str | None
    ) -> str:
        fn_note = (
            f"The target function `{target_func}` (and any starter classes/constants) are already defined in the global namespace. "
            f"Do NOT define or reimplement `{target_func}`."
            if target_func
            else "The solution code is already executed before your tests. Do NOT reimplement it."
        )
        return (
            "Write a concise, specification-faithful Python verification test suite using ONLY Python's standard library `unittest` (plus task libraries as needed).\n"
            f"{fn_note}\n\n"
            "Define ONE `unittest.TestCase` subclass (e.g., `class TestSolution(unittest.TestCase):`) with 3 to 5 independent `test_*` methods using `self.assert*` methods covering ONLY unambiguous requirements from the specification:\n"
            "1. Explicit examples, doctests, Notes, and explicitly required titles, labels, formats, and output structures.\n"
            "2. Normal valid inputs consistent with BOTH the specification wording and the starter imports: verify execution succeeds without crashing and return types, tuple arity, shapes/lengths, and core invariants match.\n"
            "3. Realistic boundary and edge inputs (e.g., empty lists/DataFrames/texts, single-element inputs, varied valid formats when format is unrestricted) to catch runtime crashes.\n"
            "4. Explicitly documented exceptions ONLY: if and ONLY if the specification explicitly names an exception to raise, verify it with `with self.assertRaises(ExpectedError): ...`.\n\n"
            "Strict anti-false-positive rules (CRITICAL):\n"
            "- NEVER import `pytest` or any third-party test framework. Use stdlib `unittest` ONLY.\n"
            "- Include all imports needed by your tests (`import unittest`, etc.). Do NOT call `unittest.main()`.\n"
            "- Do NOT test for exceptions not explicitly mentioned in the specification.\n"
            "- Do NOT assert undocumented details (undocumented plot titles/colors/styles, undocumented dict/column names, undocumented filename conventions, exact exception messages, unseeded random values, or rigid mock kwargs like `assert_called_once_with` on optional kwargs).\n"
            "- Keep all tests fast (< 2 seconds total): use small datasets, few iterations/epochs, short durations (0.2-0.5s for servers/timers), and local files in the current working directory (each test runs in an isolated temporary directory).\n"
            "- Mock external network/SMTP/interactive calls with `unittest.mock` so tests never hang or require network access.\n\n"
            "Return ONLY one ```python ... ``` code block.\n\n"
            f"TASK SPECIFICATION:\n{instruction_prompt}\n"
        )

    @staticmethod
    def _build_differential_test_prompt(
        instruction_prompt: str,
        candidate_a: str,
        candidate_b: str,
        target_func: str | None,
        api_block: str,
    ) -> str:
        fn_note = (
            f"`{target_func}` (and any starter classes/constants) are already defined in the global namespace. Do NOT redefine `{target_func}`."
            if target_func
            else "The candidate code is already executed before your tests. Do NOT reimplement it."
        )
        return (
            "You are a neutral, strictly specification-faithful verification engineer performing differential testing between CANDIDATE A and CANDIDATE B.\n"
            "Both candidates already passed a basic black-box test suite. Compare their implementations side by side against TASK SPECIFICATION and INSTALLED LIBRARY SIGNATURES to identify any concrete, specification-relevant behavioral differences.\n\n"
            "Focus ONLY on meaningful behavioral divergences grounded in the specification:\n"
            "1. Input-type and format support: Differences in handling parameter types or formats implied by the specification wording and starter imports (e.g., epoch/numeric vs datetime/string, numpy array vs DataFrame, general vs narrow string/timestamp formats).\n"
            "2. Boundary, degenerate, and scaling behavior: Differences on empty inputs, zero/single-element inputs, all-filtered/degenerate inputs, or larger valid sizes beyond any hardcoded cap.\n"
            "3. Explicit specification contracts: Differences in explicit Notes, formulas, return types/arities, exact structural/row counts, required titles/labels/names, or explicitly documented exceptions.\n"
            "4. Minimal-interface mocks and installed-API safety: Differences where one candidate adds unrequested defensive pre-checks or extra method calls on external/mocked objects, or uses API/dtype calls incompatible with the installed runtime.\n\n"
            "Decision rule (CRITICAL):\n"
            "- If CANDIDATE A and CANDIDATE B have NO meaningful specification-relevant behavioral difference (only style, naming, or undocumented details differ), respond with ONLY the single token: EQUIVALENT\n"
            "- Otherwise, return ONLY one ```python ... ``` code block containing ONE stdlib `unittest.TestCase` subclass with 2 to 4 fast, independent `test_*` methods that strictly obey TASK SPECIFICATION and directly test the concrete behavioral differences between CANDIDATE A and CANDIDATE B.\n"
            f"- {fn_note}\n"
            "- NEVER test undocumented details (undocumented plot titles/colors/styles, undocumented dict/column names, undocumented filename conventions, undocumented exceptions, exact exception text, unseeded random values, or rigid mock kwargs).\n"
            "- NEVER import `pytest` or any third-party test framework. Use stdlib `unittest` ONLY. Include all required test imports. Do NOT call `unittest.main()`.\n"
            "- Keep all tests fast (< 2 seconds total) and self-contained in the current working directory.\n\n"
            f"TASK SPECIFICATION:\n{instruction_prompt}\n\n"
            f"{api_block}"
            f"CANDIDATE A:\n```python\n{candidate_a[:4500]}\n```\n\n"
            f"CANDIDATE B:\n```python\n{candidate_b[:4500]}\n```\n"
        )

    @staticmethod
    def _build_load_repair_prompt(
        instruction_prompt: str,
        current_solution: str,
        error_text: str,
        api_block: str,
    ) -> str:
        return (
            "Your Python solution failed to compile or load in the target Python environment.\n"
            "Fix the error and return ONLY one complete, self-contained ```python ... ``` code block.\n\n"
            f"TASK SPECIFICATION:\n{instruction_prompt}\n\n"
            f"{api_block}"
            f"CURRENT SOLUTION:\n```python\n{current_solution}\n```\n\n"
            f"ERROR:\n```\n{error_text[:2500]}\n```\n"
        )

    @staticmethod
    def _build_repair_prompt(
        instruction_prompt: str,
        current_solution: str,
        test_code: str,
        error_text: str,
        api_block: str,
        is_objective: bool,
    ) -> str:
        if is_objective:
            guidance = (
                "Your Python solution crashed at runtime or timed out while executing against a specification-based `unittest` verification suite in the actual runtime environment.\n"
                "Runtime crashes inside `<solution>`, library/dtype incompatibilities, unhandled boundary/empty inputs, input-type/format mismatches, unrequested calls on mocked objects, and timeouts are high-confidence bugs.\n\n"
                "Instructions:\n"
                "1. Inspect the COMPACT FAILURE DIAGNOSTICS (including exact `<solution>` line and `SOLUTION_LOCALS`), INSTALLED LIBRARY SIGNATURES, CURRENT SOLUTION, and TASK SPECIFICATION.\n"
                "2. Fix the genuine bug(s) in `<solution>` cleanly while preserving all working behavior and remaining strictly faithful to the specification.\n"
                "3. If and ONLY if EVERY failure was caused solely by the test passing clearly invalid arguments that violate the specification, respond with ONLY the single word: KEEP_SOLUTION\n"
                "4. Otherwise, return ONLY one complete, self-contained ```python ... ``` code block with the repaired solution.\n\n"
            )
        else:
            guidance = (
                "Your Python solution executed without crashing or timing out, but one or more self-test assertions failed.\n"
                "IMPORTANT: Generated self-tests can occasionally contain overly strict or undocumented assumptions. Do NOT distort a working solution to satisfy a flawed test.\n\n"
                "Instructions:\n"
                "1. Check each failing assertion line and `TEST_LOCALS` word-for-word against the TASK SPECIFICATION.\n"
                "2. Respond with ONLY the single word `KEEP_SOLUTION` if EVERY failing assertion tests an undocumented detail (undocumented exception, undocumented dict/column name, undocumented output filename convention, undocumented format/title/encoding, rigid mock kwargs, or test logic bug) and CURRENT SOLUTION already satisfies the specification.\n"
                "3. ONLY if a failing assertion reveals an unambiguous violation of an EXPLICIT requirement, return type/structure, Note, title/label, or explicitly documented exception in the TASK SPECIFICATION, fix ONLY that genuine violation and return ONLY one complete, self-contained ```python ... ``` code block.\n\n"
            )

        return (
            f"{guidance}"
            f"TASK SPECIFICATION:\n{instruction_prompt}\n\n"
            f"{api_block}"
            f"CURRENT SOLUTION:\n```python\n{current_solution}\n```\n\n"
            f"VERIFICATION TESTS:\n```python\n{test_code}\n```\n\n"
            f"COMPACT FAILURE DIAGNOSTICS:\n```\n{error_text[:3000]}\n```\n"
        )

    @staticmethod
    def _is_equivalent_response(raw: str) -> bool:
        stripped = (raw or "").strip()
        if not stripped:
            return True
        return (
            "EQUIVALENT" in stripped
            and "def " not in stripped
            and "class " not in stripped
        )

    @staticmethod
    def _is_keep_solution(raw: str) -> bool:
        stripped = (raw or "").strip()
        if not stripped:
            return True
        return (
            "KEEP_SOLUTION" in stripped
            and "def " not in stripped
            and "class " not in stripped
        )

    @staticmethod
    def _is_non_trivial_body(body: list[ast.stmt]) -> bool:
        stmts = list(body)
        if (
            stmts
            and isinstance(stmts[0], ast.Expr)
            and isinstance(stmts[0].value, ast.Constant)
            and isinstance(stmts[0].value.value, str)
        ):
            stmts = stmts[1:]
        return any(not isinstance(s, ast.Pass) for s in stmts)

    @classmethod
    def _validate_test_code(
        cls, test_code: str, target_func: str | None, min_tests: int = 2
    ) -> tuple[bool, int, str]:
        if not test_code:
            return False, 0, "Empty test suite"
        try:
            tree = ast.parse(test_code)
        except SyntaxError as exc:
            return False, 0, f"SyntaxError in tests: {exc}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in _FORBIDDEN_TEST_IMPORTS:
                        return False, 0, f"Forbidden test import: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in _FORBIDDEN_TEST_IMPORTS:
                    return False, 0, f"Forbidden test import: {root}"

        if target_func:
            redefined = any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == target_func
                for node in tree.body
            )
            if redefined:
                return False, 0, f"Tests redefined target function {target_func}"
            references_target = any(
                isinstance(node, ast.Name) and node.id == target_func
                for node in ast.walk(tree)
            )
            if not references_target:
                return False, 0, f"Tests do not reference {target_func}"

        testcase_classes: set[str] = set()
        class_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        changed = True
        while changed:
            changed = False
            for cnode in class_nodes:
                if cnode.name in testcase_classes:
                    continue
                for base in cnode.bases:
                    if (
                        isinstance(base, ast.Name)
                        and (base.id == "TestCase" or base.id in testcase_classes)
                    ) or (isinstance(base, ast.Attribute) and base.attr == "TestCase"):
                        testcase_classes.add(cnode.name)
                        changed = True
                        break

        method_count = 0
        for cnode in class_nodes:
            if cnode.name not in testcase_classes:
                continue
            seen_methods: set[str] = set()
            for item in cnode.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("test_"):
                    req_pos = len(item.args.args) - len(item.args.defaults)
                    req_kw = sum(1 for d in item.args.kw_defaults if d is None)
                    max_pos = 1 + len(item.decorator_list)
                    if (
                        req_pos <= max_pos
                        and req_kw == 0
                        and cls._is_non_trivial_body(item.body)
                    ):
                        seen_methods.add(item.name)
            method_count += len(seen_methods)

        if method_count >= min_tests:
            return True, method_count, ""

        func_names: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                req_pos = len(node.args.args) - len(node.args.defaults)
                req_kw = sum(1 for d in node.args.kw_defaults if d is None)
                max_pos = len(node.decorator_list)
                if (
                    req_pos <= max_pos
                    and req_kw == 0
                    and cls._is_non_trivial_body(node.body)
                ):
                    func_names.add(node.name)

        if len(func_names) >= min_tests:
            return True, len(func_names), ""

        return (
            False,
            0,
            f"Insufficient valid tests (methods={method_count}, funcs={len(func_names)}, min={min_tests})",
        )

    def _check_load(
        self, solution_code: str, target_func: str | None
    ) -> tuple[bool, str]:
        if not solution_code.strip():
            return False, "Empty solution code"
        try:
            ast.parse(solution_code)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"

        check_target = (
            f'assert {target_func!r} in _ns and callable(_ns[{target_func!r}]), '
            f'"Expected callable {target_func}"'
            if target_func
            else ""
        )
        runner = (
            "import os, warnings\n"
            'os.environ.setdefault("MPLBACKEND", "Agg")\n'
            'warnings.filterwarnings("ignore")\n'
            f"_sol_src = {solution_code!r}\n"
            '_ns = {"__name__": "__solution__"}\n'
            'exec(compile(_sol_src, "<solution>", "exec"), _ns)\n'
            f"{check_target}\n"
        )
        return run_python_sandbox(runner, timeout_sec=self.SANDBOX_TIMEOUT_SEC)

    def _run_verification(
        self, solution_code: str, test_code: str, min_tests: int = 2
    ) -> tuple[bool, str]:
        runner = (
            f"_sol_src = {solution_code!r}\n"
            f"_test_src = {test_code!r}\n"
            f"_min_tests = {int(min_tests)}\n"
            + _VERIFICATION_RUNNER_BODY
        )
        return run_python_sandbox(runner, timeout_sec=self.SANDBOX_TIMEOUT_SEC)

    @staticmethod
    def _parse_summary(err: str) -> dict[str, int] | None:
        m = re.search(
            r"VERIFICATION_SUMMARY:\s*passed=(\d+)\s+executed=(\d+)\s+total=(\d+)\s+"
            r"solution_crashes=(\d+)\s+assertion_fails=(\d+)\s+test_bugs=(\d+)\s+setup_fails=(\d+)",
            err or "",
        )
        if not m:
            return None
        keys = (
            "passed",
            "executed",
            "total",
            "solution_crashes",
            "assertion_fails",
            "test_bugs",
            "setup_fails",
        )
        return {k: int(v) for k, v in zip(keys, m.groups())}

    @classmethod
    def _classify_run_failure(cls, err: str) -> str:
        if not err or "TEST_SUITE_LOAD_ERROR:" in err:
            return "test_infra"
        if "TimeoutError" in err:
            return "objective"
        summary = cls._parse_summary(err)
        if summary is not None:
            if summary["solution_crashes"] > 0:
                return "objective"
            if summary["assertion_fails"] > 0:
                return "assertion_only"
            return "test_infra"
        if "[SOLUTION_CRASH]" in err or 'File "<solution>"' in err:
            return "objective"
        if "[ASSERTION_FAIL]" in err:
            return "assertion_only"
        return "test_infra"

    @classmethod
    def _score_result(
        cls, load_ok: bool, verify_ok: bool, err: str, total_tests: int
    ) -> tuple[int, int, int, int, int]:
        if verify_ok:
            return (1, 1, 1, 0, total_tests)
        if "TimeoutError" in (err or ""):
            return (1 if load_ok else 0, 0, 0, -(total_tests + 1), 0)
        summary = cls._parse_summary(err)
        if summary is not None:
            passed = summary["passed"]
            crashes = summary["solution_crashes"]
            no_objective = 0 if crashes > 0 else 1
            return (1 if load_ok else 0, 0, no_objective, -crashes, passed)
        has_crash = "[SOLUTION_CRASH]" in (err or "") or 'File "<solution>"' in (
            err or ""
        )
        return (1 if load_ok else 0, 0, 0 if has_crash else 1, -1 if has_crash else 0, 0)