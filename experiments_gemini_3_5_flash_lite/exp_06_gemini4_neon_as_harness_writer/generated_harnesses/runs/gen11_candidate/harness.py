import ast
import re
import sys
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FORBIDDEN_TEST_IMPORTS = frozenset({"pytest", "nose", "nose2", "hypothesis"})
_STDLIB_MODULES = frozenset(getattr(sys, "stdlib_module_names", frozenset())) | {
    "typing",
    "collections",
    "itertools",
    "functools",
    "datetime",
    "pathlib",
    "unittest",
    "os",
    "sys",
    "re",
    "math",
    "random",
    "json",
    "csv",
    "io",
    "time",
    "socket",
    "select",
    "queue",
    "threading",
    "subprocess",
    "zipfile",
    "statistics",
    "email",
    "smtplib",
    "getpass",
    "base64",
    "ipaddress",
}
_DATAFRAME_ONLY_ATTRS = frozenset({"columns", "iloc", "loc", "iterrows", "itertuples", "to_numpy"})
_FS_PRECHECK_CALLS = frozenset({"exists", "isfile", "isdir", "is_file", "is_dir", "is_zipfile"})
_DEGENERATE_SINK_METHODS = frozenset({"plot", "pie", "fit_transform", "fit"})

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


class StaticAuditVerificationHarness(AgenticHarness):
    """AST static-analysis-guided falsification and regression-safe repair harness.

    Primary intervention:
    Eliminate confirmation-biased `VERIFIED_OK` rubber-stamping after a draft
    passes its black-box suite—without introducing forced-adversarial test
    regressions—by pairing zero-cost deterministic AST static analysis with
    execution-grounded falsification:
    1. Generate a clean, minimal initial draft (Call 1) and run a free sandbox
       syntax/import/entrypoint check.
    2. Generate an independent black-box stdlib `unittest` suite T1 (Call 2)
       blind to the draft, and execute it with compact diagnostics.
    3. Branch adaptively:
       - If Draft fails T1: run failure-class-gated, monotonic regression-safe
         repair (Calls 3-4) with lazy installed-library introspection.
       - If Draft passes T1: run a deterministic, zero-call AST static analyzer
         comparing Draft against the starter code and specification (checking
         starter signature/constant/import fidelity, unmentioned third-party
         input-type assumptions, hardcoded pool caps, rigid single-format
         parsing, unrequested filesystem pre-checks, and unguarded degenerate
         sinks). Feed concrete AST findings into the skeptical falsification
         audit (Call 3) to either confirm `VERIFIED_OK` or generate a focused
         1-2 test counterexample T2. Only if T2 concretely breaks Draft in the
         sandbox is Call 4 invoked for repair, guarded by a strict dual-suite
         regression gate (100% pass on T1 + verified resolution on T2).
    """

    MAX_CALLS = 4
    SANDBOX_TIMEOUT_SEC = 15

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="StaticAuditVerificationHarness",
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

        # Step 1: Clean, minimal initial draft (preserve strong one-shot prior)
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

        t1_usable = False
        t1_ok = False
        t1_raw_err = ""
        if not t1_valid:
            trace.error_history.append(f"[t1_gen_invalid] {t1_invalid_reason}")
        else:
            t1_ok, t1_raw_err = self._run_verification(
                best_solution, t1_code, min_tests=2
            )
            if t1_ok:
                t1_usable = True
            else:
                t1_err_check = self._clean_error(t1_raw_err)
                if self._classify_run_failure(t1_err_check) == "test_infra":
                    trace.error_history.append(
                        f"[t1_infra_error] {t1_err_check[:1000]}"
                    )
                else:
                    t1_usable = True

        # Branch A: Draft passed T1 (or T1 had infra error + static findings exist)
        # -> AST static-analysis-guided falsification critique (Call 3)
        if t1_ok or not t1_usable:
            static_findings = self._analyze_draft_ast(
                row.instruction_prompt, best_solution, target_func
            )
            if not t1_ok and not static_findings:
                return finish(best_solution)
            if calls_used >= self.MAX_CALLS:
                return finish(best_solution)

            raw_critique = call_model(
                self._build_falsification_prompt(
                    row.instruction_prompt,
                    best_solution,
                    target_func,
                    get_api_block(),
                    static_findings,
                )
            )
            if self._is_verified_ok(raw_critique):
                return finish(best_solution)

            t2_code = extract_python_code(raw_critique).strip()
            t2_valid, t2_total, t2_invalid_reason = self._validate_test_code(
                t2_code, target_func, min_tests=1
            )
            if not t2_valid:
                trace.error_history.append(f"[t2_gen_invalid] {t2_invalid_reason}")
                return finish(best_solution)

            t2_ok, t2_raw_err = self._run_verification(
                best_solution, t2_code, min_tests=1
            )
            if t2_ok:
                return finish(best_solution)

            t2_err = self._clean_error(t2_raw_err)
            t2_class = self._classify_run_failure(t2_err)
            if t2_class == "test_infra":
                trace.error_history.append(f"[t2_infra_error] {t2_err[:800]}")
                return finish(best_solution)

            # Without a passing T1 regression gate, only repair objective crashes
            if not t1_ok and t2_class != "objective":
                return finish(best_solution)

            trace.error_history.append(f"[falsify_hit:{t2_class}] {t2_err[:1000]}")
            if calls_used >= self.MAX_CALLS:
                return finish(best_solution)

            # Call 4: Repair against confirmed counterexample T2 with dual-suite gate
            t2_base_score = self._score_result(True, False, t2_err, t2_total)
            raw_repair = call_model(
                self._build_repair_prompt(
                    row.instruction_prompt,
                    best_solution,
                    t2_code,
                    t2_err,
                    get_api_block(),
                    is_objective=(t2_class == "objective"),
                )
            )
            if self._is_keep_solution(raw_repair):
                return finish(best_solution)

            candidate = self._extract_solution_code(raw_repair, target_func)
            if not candidate or candidate == best_solution:
                return finish(best_solution)

            cand_load_ok, cand_load_err = self._check_load(candidate, target_func)
            if not cand_load_ok:
                trace.error_history.append(
                    f"[falsify_repair_load_fail] {self._clean_error(cand_load_err)[:800]}"
                )
                return finish(best_solution)

            # Dual-suite gate part 1: if T1 was valid, candidate MUST pass 100% of T1
            if t1_ok:
                cand_t1_ok, cand_t1_err = self._run_verification(
                    candidate, t1_code, min_tests=2
                )
                if not cand_t1_ok:
                    trace.error_history.append(
                        f"[falsify_repair_t1_regress] {self._clean_error(cand_t1_err)[:800]}"
                    )
                    return finish(best_solution)

            # Dual-suite gate part 2: candidate must resolve (or strictly improve objective crashes on) T2
            cand_t2_ok, cand_t2_raw_err = self._run_verification(
                candidate, t2_code, min_tests=1
            )
            cand_t2_err = self._clean_error(cand_t2_raw_err)
            if cand_t2_ok:
                return finish(candidate)

            if self._classify_run_failure(cand_t2_err) == "test_infra":
                trace.error_history.append(
                    f"[falsify_repair_t2_infra] {cand_t2_err[:800]}"
                )
                return finish(best_solution)

            cand_t2_score = self._score_result(True, False, cand_t2_err, t2_total)
            trace.error_history.append(
                f"[falsify_repair_t2_fail] {cand_t2_err[:1000]}"
            )
            if t2_class == "objective" and cand_t2_score > t2_base_score:
                return finish(candidate)
            return finish(best_solution)

        # Branch B: Draft failed T1 -> failure-class-gated monotonic repair (Calls 3-4)
        t1_err = self._clean_error(t1_raw_err)
        failure_class = self._classify_run_failure(t1_err)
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

    # ------------------------------------------------------------------
    # Deterministic AST Static Contract & Assumption Analyzer
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_starter_ast(instruction_prompt: str) -> ast.Module | None:
        blocks = _FENCED_PY_RE.findall(instruction_prompt or "")
        if not blocks:
            return None
        starter_src = blocks[-1].strip()
        if not starter_src:
            return None
        for suffix in ("", "\n    pass\n", "\n        pass\n"):
            try:
                return ast.parse(starter_src + suffix)
            except SyntaxError:
                continue
        return None

    @staticmethod
    def _collect_imports(tree: ast.Module) -> tuple[set[str], dict[str, str]]:
        root_mods: set[str] = set()
        bound_names: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    root_mods.add(root)
                    bound_names[alias.asname or root] = root
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    root_mods.add(root)
                    for alias in node.names:
                        if alias.name != "*":
                            bound_names[alias.asname or alias.name] = root
        return root_mods, bound_names

    @staticmethod
    def _find_func_def(
        tree: ast.Module, target_func: str | None
    ) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        funcs = [
            n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if target_func:
            for fn in reversed(funcs):
                if fn.name == target_func:
                    return fn
        return funcs[-1] if funcs else None

    @classmethod
    def _analyze_draft_ast(
        cls,
        instruction_prompt: str,
        draft_code: str,
        target_func: str | None,
    ) -> list[str]:
        if not draft_code.strip():
            return []
        try:
            draft_tree = ast.parse(draft_code)
        except SyntaxError:
            return []

        draft_fn = cls._find_func_def(draft_tree, target_func)
        if draft_fn is None:
            return []

        findings: list[str] = []
        prompt_lower = (instruction_prompt or "").lower()
        starter_tree = cls._parse_starter_ast(instruction_prompt)

        draft_mods, _ = cls._collect_imports(draft_tree)
        starter_mods: set[str] = set()
        starter_bound: dict[str, str] = {}
        starter_fn = None

        if starter_tree is not None:
            starter_mods, starter_bound = cls._collect_imports(starter_tree)
            starter_fn = cls._find_func_def(starter_tree, target_func)

            # 1. Starter signature fidelity check
            if starter_fn is not None:
                s_args = [a.arg for a in starter_fn.args.args]
                d_args = [a.arg for a in draft_fn.args.args]
                s_req = len(s_args) - len(starter_fn.args.defaults)
                d_req = len(d_args) - len(draft_fn.args.defaults)
                if d_args[: len(s_args)] != s_args or d_req > s_req:
                    findings.append(
                        f"Starter signature expects parameters {s_args} (required={s_req}), "
                        f"but draft defines {d_args} (required={d_req})."
                    )

            # 2. Unmentioned third-party import / DataFrame-type assumption
            extra_third_party = sorted(
                m
                for m in (draft_mods - starter_mods)
                if m not in _STDLIB_MODULES
                and not re.search(rf"\b{re.escape(m)}\b", prompt_lower)
                and not (
                    m == "matplotlib"
                    and any(
                        w in prompt_lower
                        for w in ("plot", "chart", "axes", "figure", "histogram", "scatter")
                    )
                )
            )
            if extra_third_party:
                findings.append(
                    f"Draft imports third-party package(s) {extra_third_party} absent from starter imports "
                    "and prompt text; check whether it assumes caller input types not implied by the starter."
                )

            # Detect DataFrame-only attribute accesses when pandas/DataFrame is absent from starter & prompt
            if (
                "pandas" not in starter_mods
                and "pandas" not in prompt_lower
                and "dataframe" not in prompt_lower
            ):
                df_attrs_used: set[str] = set()
                for node in ast.walk(draft_fn):
                    if isinstance(node, ast.Attribute) and node.attr in _DATAFRAME_ONLY_ATTRS:
                        df_attrs_used.add(node.attr)
                if df_attrs_used:
                    findings.append(
                        f"Draft accesses DataFrame-specific attribute(s) {sorted(df_attrs_used)} "
                        "even though `pandas`/DataFrame is absent from starter imports and specification; "
                        "caller may pass a numpy array, list, or dict instead."
                    )

            # 3. Unused starter constants or starter imports
            starter_consts = []
            for node in starter_tree.body:
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id.isupper() and len(tgt.id) > 1:
                            starter_consts.append(tgt.id)
            used_names_in_fn = {
                n.id
                for n in ast.walk(draft_fn)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            unused_consts = [c for c in starter_consts if c not in used_names_in_fn]
            if unused_consts:
                findings.append(
                    f"Starter constant(s) {unused_consts} are not referenced inside `{draft_fn.name}`."
                )

        # 4. Hardcoded finite pool cap / truncation check
        literal_pools: dict[str, int] = {}
        for scope_nodes in (draft_tree.body, draft_fn.body):
            for node in scope_nodes:
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and isinstance(node.value, (ast.List, ast.Tuple))
                    and len(node.value.elts) >= 4
                    and all(isinstance(e, ast.Constant) for e in node.value.elts)
                ):
                    literal_pools[node.targets[0].id] = len(node.value.elts)

        if literal_pools:
            capped_pools: set[str] = set()
            for node in ast.walk(draft_fn):
                if isinstance(node, ast.Call):
                    fn_name = (
                        node.func.id
                        if isinstance(node.func, ast.Name)
                        else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                    )
                    if fn_name == "min":
                        for arg in node.args:
                            if (
                                isinstance(arg, ast.Call)
                                and isinstance(arg.func, ast.Name)
                                and arg.func.id == "len"
                                and arg.args
                                and isinstance(arg.args[0], ast.Name)
                                and arg.args[0].id in literal_pools
                            ):
                                capped_pools.add(arg.args[0].id)
                    elif fn_name == "sample" and len(node.args) >= 2:
                        if isinstance(node.args[0], ast.Name) and node.args[0].id in literal_pools:
                            capped_pools.add(node.args[0].id)
            for pname in sorted(capped_pools):
                findings.append(
                    f"Draft caps or samples from hardcoded literal list `{pname}` (length {literal_pools[pname]}); "
                    f"check if passing a larger valid count (e.g. > {literal_pools[pname]}) causes silent truncation or ValueError."
                )

        # 5. Rigid single-format datetime parsing & epoch/numeric step check
        has_strptime_or_iso: list[str] = []
        has_try_except = any(isinstance(n, ast.Try) for n in ast.walk(draft_fn))
        has_date_range_param_freq = False
        fn_params = {a.arg for a in draft_fn.args.args}
        for node in ast.walk(draft_fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr == "fromisoformat":
                    has_strptime_or_iso.append("fromisoformat")
                elif attr == "strptime" and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                    has_strptime_or_iso.append(f"strptime({node.args[1].value!r})")
                elif attr == "date_range":
                    for kw in node.keywords:
                        if kw.arg == "freq" and isinstance(kw.value, ast.Name) and kw.value.id in fn_params:
                            has_date_range_param_freq = True

        if (
            has_strptime_or_iso
            and not has_try_except
            and not re.search(r"%[YmdHMS]|iso\s*8601|isoformat", prompt_lower)
        ):
            findings.append(
                f"Draft parses timestamps with rigid single-format `{has_strptime_or_iso[0]}` and no fallback, "
                "though the specification does not mandate a fixed format; test varied valid timestamp formats."
            )

        if has_date_range_param_freq and "epoch" in prompt_lower:
            checks_numeric = any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "isinstance"
                for n in ast.walk(draft_fn)
            )
            if not checks_numeric:
                findings.append(
                    "Specification mentions 'epoch' time, but draft passes a parameter directly to "
                    "`date_range(freq=...)` without handling numeric epoch timestamps/step sizes."
                )

        # 6. Unrequested filesystem pre-checks & unguarded degenerate-input sinks
        spec_mentions_missing = any(
            kw in prompt_lower
            for kw in ("filenotfounderror", "does not exist", "not exist", "non-existent", "nonexistent")
        )
        if not spec_mentions_missing:
            fs_checks: set[str] = set()
            for node in ast.walk(draft_fn):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in _FS_PRECHECK_CALLS:
                        fs_checks.add(node.func.attr)
            if fs_checks:
                findings.append(
                    f"Draft adds filesystem/archive pre-check(s) {sorted(fs_checks)} not required by the "
                    "specification; verify this does not skip mocked entries when callers mock I/O without real files."
                )

        # Check degenerate-input sinks without an empty/ValueError guard
        sinks_used: set[str] = set()
        has_empty_guard = False
        for node in ast.walk(draft_fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in _DEGENERATE_SINK_METHODS:
                    sinks_used.add(node.func.attr)
            elif isinstance(node, ast.If):
                test_src = ast.dump(node.test)
                if "empty" in test_src or "UnaryOp(op=Not()" in test_src or "id='len'" in test_src:
                    has_empty_guard = True
            elif isinstance(node, ast.ExceptHandler):
                has_empty_guard = True

        if sinks_used and not has_empty_guard:
            findings.append(
                f"Draft calls {sorted(sinks_used)} with no apparent empty/degenerate-input guard "
                "(e.g., empty list/DataFrame or all-stopword/empty vocabulary); test boundary empty inputs."
            )

        return findings[:4]

    # ------------------------------------------------------------------
    # Prompt Builders & Helpers
    # ------------------------------------------------------------------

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
            "- Do NOT assert undocumented details (undocumented plot titles/colors/styles, undocumented dict/column names, exact exception messages, unseeded random values, or rigid mock kwargs like `assert_called_once_with` on optional kwargs).\n"
            "- Keep all tests fast (< 2 seconds total): use small datasets, few iterations/epochs, short durations (0.2-0.5s for servers/timers), and local files in the current working directory (each test runs in an isolated temporary directory).\n"
            "- Mock external network/SMTP/interactive calls with `unittest.mock` so tests never hang or require network access.\n\n"
            "Return ONLY one ```python ... ``` code block.\n\n"
            f"TASK SPECIFICATION:\n{instruction_prompt}\n"
        )

    @staticmethod
    def _build_falsification_prompt(
        instruction_prompt: str,
        draft_solution: str,
        target_func: str | None,
        api_block: str,
        static_findings: list[str],
    ) -> str:
        fn_note = (
            f"`{target_func}` (and any starter classes/constants) are already defined in the global namespace. Do NOT redefine `{target_func}`."
            if target_func
            else "The solution code is already executed before your tests. Do NOT reimplement it."
        )
        if static_findings:
            bullets = "\n".join(f"- {item}" for item in static_findings)
            static_block = (
                "AUTOMATED AST STATIC ANALYSIS WARNINGS ON DRAFT SOLUTION (INVESTIGATE EACH CAREFULLY):\n"
                f"{bullets}\n\n"
            )
        else:
            static_block = ""

        return (
            "You are a skeptical, high-precision code reviewer auditing DRAFT SOLUTION against TASK SPECIFICATION and INSTALLED LIBRARY SIGNATURES.\n"
            "The draft already passed a basic verification suite. Determine whether any AUTOMATED AST STATIC ANALYSIS WARNING or line-by-line review reveals an INDISPUTABLE, CONCRETE BUG that could fail an unseen specification-faithful test suite.\n\n"
            "Check ONLY for high-confidence, specification-grounded defects:\n"
            "1. Input-type or format rigidity: Does the draft assume a narrower input type or single string/data format than the specification and starter imports imply (e.g., relying on attributes of a library absent from starter imports, rejecting numeric/epoch inputs implied by the wording, or hardcoding one format when unspecified)?\n"
            "2. Unhandled valid boundary/degenerate/scaling inputs: Does an empty input, zero/single-element case, all-filtered/empty-vocabulary input, or larger valid count beyond a hardcoded pool cause a crash or silent truncation?\n"
            "3. Explicit specification contract violation: Wrong return type/tuple arity, missing or misplaced explicit title/label/name/Note requirement, wrong structure/row/element count, or missing/wrong explicitly documented exception.\n"
            "4. Installed API/runtime incompatibility or unrequested external pre-checks: Calls incompatible with installed library signatures, unsafe dtype checks, unrequested extra methods/guards on external or mocked objects, or blocking defaults that risk timing out.\n\n"
            "Decision rule (CRITICAL — avoid false alarms):\n"
            "- Evaluate every static analysis warning objectively against the specification; dismiss any warning that is benign under the specification.\n"
            "- If DRAFT SOLUTION has NO indisputable, concrete bug under the specification, respond with ONLY the single token: VERIFIED_OK\n"
            "- ONLY if you found an indisputable bug, return ONLY one ```python ... ``` code block containing a stdlib `unittest.TestCase` subclass with 1 to 2 fast `test_*` methods that strictly obey the specification and EXPOSE the bug on DRAFT SOLUTION.\n"
            f"- {fn_note}\n"
            "- NEVER import `pytest` or third-party test frameworks. Do NOT call `unittest.main()`. Do NOT assert undocumented details or pass specification-invalid inputs (except for explicitly documented exceptions).\n"
            "- For external I/O/network/filesystem mocking tests, use minimal fakes providing only the standard interface needed by the task so unrequested extra calls or pre-checks are caught.\n\n"
            f"TASK SPECIFICATION:\n{instruction_prompt}\n\n"
            f"{api_block}"
            f"{static_block}"
            f"DRAFT SOLUTION:\n```python\n{draft_solution[:6000]}\n```\n"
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
                "Runtime crashes inside `<solution>`, library/dtype incompatibilities, unhandled boundary/empty/scaling inputs, input-type/format mismatches, unrequested calls or pre-checks on mocked objects, and timeouts are high-confidence bugs.\n\n"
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
                "2. Respond with ONLY the single word `KEEP_SOLUTION` if EVERY failing assertion tests an undocumented detail (undocumented exception, undocumented dict/column name, undocumented format/title/encoding, rigid mock kwargs, or test logic bug) and CURRENT SOLUTION already satisfies the specification.\n"
                "3. ONLY if a failing assertion reveals an unambiguous violation of an EXPLICIT requirement, return type/structure/size, Note, title/label, or explicitly documented exception in the TASK SPECIFICATION, fix ONLY that genuine violation and return ONLY one complete, self-contained ```python ... ``` code block.\n\n"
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
    def _is_verified_ok(raw: str) -> bool:
        stripped = (raw or "").strip()
        if not stripped:
            return True
        return (
            "VERIFIED_OK" in stripped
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