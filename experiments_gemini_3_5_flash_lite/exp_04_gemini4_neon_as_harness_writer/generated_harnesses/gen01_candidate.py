import time
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
from auto_harness_with_tools import introspect_libs, parse_libs_field


class IntrospectTestRepairHarness(AgenticHarness):
    """Uses library introspection, targeted sandbox self-tests, and compact traceback repair."""

    def _preamble(self, libs: list[str]) -> str:
        if any(lib in ("matplotlib", "seaborn") for lib in libs):
            return "import matplotlib\nmatplotlib.use('Agg')\n"
        return ""

    def _run_sandbox(self, code: str, libs: list[str], tests: str = "") -> tuple[bool, str]:
        script = f"{self._preamble(libs)}{code}\n\n{tests}" if tests else f"{self._preamble(libs)}{code}"
        return run_python_sandbox(script, timeout_sec=10)

    def _tail(self, text: str, limit: int = 1800) -> str:
        text = (text or "").strip()
        return text[-limit:] if len(text) > limit else text

    def _generate_solution(
        self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, libs: list[str], api_docs: str
    ) -> str:
        api_section = f"\nInstalled library API reference:\n{api_docs}\n" if api_docs else ""
        prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\n"
            "Requirements:\n"
            "- Match the exact starter imports, constants, function name, and signature in the prompt.\n"
            "- Follow the installed library API signatures accurately (avoid deprecated args/methods).\n"
            "- Handle edge cases cleanly: empty inputs/DataFrames, all-filtered text, categorical vs. numeric data.\n"
            "- Raise the exact exceptions specified; do not silently coerce invalid types if TypeError/ValueError applies.\n"
            "- Return the exact expected object type and structure.\n"
            f"Libraries: {', '.join(libs) if libs else 'stdlib'}\n"
            f"{api_section}\n"
            f"Task:\n{row.instruction_prompt}\n\n"
            "Return ONLY one ```python ... ``` block."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def _generate_tests(
        self, client: GemmaClient, trace: TaskTrace, row: DataSetRow, solution: str
    ) -> str:
        prompt = (
            "Write a concise, runnable Python self-test script for the candidate solution below.\n"
            "Rules:\n"
            "- Assume the candidate solution is ALREADY defined in scope; do NOT redefine the target function.\n"
            "- Write 4-6 fast assertions inside a `run_tests()` function and call `run_tests()` at the bottom.\n"
            "- Cover: (1) normal valid inputs & exact return types/shapes/plot artists, "
            "(2) edge cases (empty inputs, empty DataFrames, categorical vs. numeric inputs if relevant), "
            "(3) required exceptions via try/except.\n"
            "- Use `tempfile.TemporaryDirectory()` for any filesystem tests.\n"
            "- Mock any interactive/network/email calls (`getpass`, `input`, `smtplib`, HTTP) with `unittest.mock.patch`.\n\n"
            f"Task specification:\n{row.instruction_prompt}\n\n"
            f"Candidate solution:\n```python\n{solution}\n```\n\n"
            "Return ONLY one ```python ... ``` block containing the test script."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage, max_output_tokens=2048))

    def _repair_solution(
        self,
        client: GemmaClient,
        trace: TaskTrace,
        row: DataSetRow,
        api_docs: str,
        solution: str,
        error_msg: str,
        tests: str = "",
    ) -> str:
        api_section = f"\nInstalled API reference:\n{api_docs[:2000]}\n" if api_docs else ""
        test_section = f"\nSelf-test script:\n```python\n{tests}\n```\n" if tests else ""
        prompt = (
            "The candidate solution failed sandbox execution. Diagnose the root cause from the traceback "
            "and return a complete, fixed, self-contained Python solution.\n"
            "- Keep the exact starter imports, constants, and function signature.\n"
            "- Fix genuine API, edge-case, return-type, or exception bugs while staying faithful to the task spec.\n"
            f"{api_section}\n"
            f"Task specification:\n{row.instruction_prompt}\n\n"
            f"Current solution:\n```python\n{solution}\n```\n"
            f"{test_section}\n"
            f"Traceback / Error:\n```\n{self._tail(error_msg)}\n```\n\n"
            "Return ONLY one ```python ... ``` block with the complete corrected solution."
        )
        return extract_python_code(client.generate(prompt, usage=trace.usage))

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(
            task_id=row.task_id,
            model=client.model,
            harness_name="IntrospectTestRepairHarness",
        )
        libs = parse_libs_field(row.libs)
        try:
            api_docs = (introspect_libs(row.libs, row.instruction_prompt) or "")[:3500]
        except Exception:
            api_docs = ""

        turns = 0
        solution = self._generate_solution(client, trace, row, libs, api_docs)
        turns += 1

        if solution:
            ok_base, err_base = self._run_sandbox(solution, libs)
            if not ok_base and turns < 4:
                repaired = self._repair_solution(client, trace, row, api_docs, solution, err_base)
                turns += 1
                if repaired:
                    ok_rep, _ = self._run_sandbox(repaired, libs)
                    if ok_rep:
                        solution, ok_base = repaired, True

            if ok_base and turns < 4:
                tests = self._generate_tests(client, trace, row, solution)
                turns += 1
                if tests and "def task_func(" not in tests:
                    ok_test, err_test = self._run_sandbox(solution, libs, tests)
                    if not ok_test and turns < 4:
                        repaired = self._repair_solution(
                            client, trace, row, api_docs, solution, err_test, tests
                        )
                        turns += 1
                        if repaired:
                            ok_rep_test, _ = self._run_sandbox(repaired, libs, tests)
                            if ok_rep_test:
                                solution = repaired
                            else:
                                ok_rep_base, _ = self._run_sandbox(repaired, libs)
                                is_runtime_crash = "AssertionError" not in self._tail(err_test, 400)
                                if ok_rep_base and is_runtime_crash:
                                    solution = repaired

        trace.final_solution = solution
        trace.turns_used = turns
        trace.latency_sec = round(time.time() - t0, 2)
        return trace