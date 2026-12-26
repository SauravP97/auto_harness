import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
from auto_harness_with_tools import introspect_libs, parse_libs_field


def _check_syntax(code: str) -> tuple[bool, str]:
    if not code or not code.strip():
        return False, "Empty Python code extracted."
    try:
        compile(code, "<candidate>", "exec")
        return True, ""
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"


def _build_sandbox_script(solution: str, test_code: str, libs: list[str]) -> str:
    preamble = [
        "import os, tempfile, shutil, atexit",
        "_tmp_dir = tempfile.mkdtemp(prefix='meta_harness_')",
        "os.chdir(_tmp_dir)",
        "atexit.register(shutil.rmtree, _tmp_dir, True)",
    ]
    if any(lib in ("matplotlib", "seaborn") for lib in libs):
        preamble.extend(
            [
                "os.environ['MPLBACKEND'] = 'Agg'",
                "import matplotlib",
                "matplotlib.use('Agg')",
            ]
        )
    parts = ["\n".join(preamble), solution]
    if test_code.strip():
        parts.append(test_code)
    return "\n\n".join(parts) + "\n"


def _compact_error(output: str, max_chars: int = 1500) -> str:
    text = (output or "").strip()
    if len(text) <= max_chars:
        return text
    return "...[truncated]...\n" + text[-max_chars:]


class IntrospectTestRepairHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name=self.__class__.__name__,
        )
        libs = parse_libs_field(row.libs)
        api_docs = (introspect_libs(row.libs, row.instruction_prompt) or "").strip()
        api_section = (
            f"\nVerified installed library signatures:\n{api_docs[:2500]}\n"
            if api_docs
            else ""
        )

        # Turn 1: Generate clean, API-aligned solution
        draft_prompt = (
            "Write a complete, self-contained Python solution for the task below.\n"
            "Requirements:\n"
            "- Preserve the exact starter imports, constants, and function signature.\n"
            "- Keep code concise (no verbose docstrings); use the verified library APIs and their standard semantics.\n"
            "- Handle edge cases cleanly (empty/minimal inputs, missing paths, invalid values) and raise every specified exception.\n"
            "- If a DataFrame column name is not explicitly named in the prompt, resolve it flexibly (case-insensitive match or numeric fallback).\n"
            "- For plots, render only the requested elements (no extra unrequested reference lines), set exact requested titles/labels, and return the exact requested objects.\n"
            "- For HTTP/network calls, avoid brittle status_code != 200 checks when response.raise_for_status() works for both live and mocked responses.\n"
            "- Return ONLY one ```python ... ``` block.\n"
            f"{api_section}\nTask:\n{row.instruction_prompt}\n"
        )
        raw_draft = client.generate(
            draft_prompt, usage=trace.usage, max_output_tokens=4096
        )
        solution = extract_python_code(raw_draft)
        turns = 1

        syn_ok, syn_err = _check_syntax(solution)
        test_code = ""
        needs_repair = not syn_ok
        failure_output = syn_err

        # Turn 2: Targeted self-tests (only if solution parses cleanly)
        if syn_ok:
            test_prompt = (
                "Write a concise Python test script (<= 55 lines) to verify the candidate solution against the task specification.\n"
                "Rules:\n"
                "- Assume the solution is already executed in the same namespace; do NOT redefine or import the target function.\n"
                "- Test normal behavior (exact return types, values, keys/columns, plot titles/labels/line counts, or files).\n"
                "- Test edge cases (empty/boundary inputs) and every required exception.\n"
                "- Mock external network/socket/blocking I/O with unittest.mock so execution finishes in < 3s.\n"
                "- End with `print('ALL_TESTS_PASSED')`. Return ONLY one ```python ... ``` block.\n\n"
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Candidate solution:\n```python\n{solution}\n```\n"
            )
            raw_tests = client.generate(
                test_prompt, usage=trace.usage, max_output_tokens=2048
            )
            turns += 1
            candidate_tests = extract_python_code(raw_tests)
            tests_syn_ok, _ = _check_syntax(candidate_tests)
            test_code = candidate_tests if tests_syn_ok else ""

            script = _build_sandbox_script(solution, test_code, libs)
            ok, out = run_python_sandbox(script, timeout_sec=10)
            passed = ok and (not test_code or "ALL_TESTS_PASSED" in out)
            if not passed:
                needs_repair = True
                failure_output = out or "Sandbox execution failed without output."

        # Turn 3: Compact traceback repair (only on failure)
        if needs_repair:
            err_tail = _compact_error(failure_output)
            if hasattr(trace, "errors") and isinstance(trace.errors, list):
                trace.errors.append(err_tail[:500])

            repair_prompt = (
                "The candidate Python solution failed verification. Diagnose the root cause from the traceback.\n"
                "Fix any bugs in the solution (API mismatches, edge cases, return types/structures, exceptions, plot elements, or spec deviations).\n"
                "If the failure was caused only by a buggy test, still double-check the solution against all task requirements.\n"
                "Return ONLY one ```python ... ``` block with the complete corrected solution (no test code).\n"
                f"{api_section[:1600]}\n"
                f"Task:\n{row.instruction_prompt}\n\n"
                f"Current solution:\n```python\n{solution}\n```\n\n"
                + (
                    f"Self-test script:\n```python\n{test_code}\n```\n\n"
                    if test_code
                    else ""
                )
                + f"Traceback / output:\n```\n{err_tail}\n```\n"
            )
            raw_repair = client.generate(
                repair_prompt, usage=trace.usage, max_output_tokens=4096
            )
            turns += 1
            repaired = extract_python_code(raw_repair)
            rep_syn_ok, _ = _check_syntax(repaired)
            if rep_syn_ok:
                # Smoke-check repaired solution in sandbox before committing
                smoke_ok, _ = run_python_sandbox(
                    _build_sandbox_script(repaired, "", libs), timeout_sec=10
                )
                if smoke_ok or not syn_ok:
                    solution = repaired

        trace.final_solution = solution
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
