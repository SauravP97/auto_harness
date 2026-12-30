import json
import time

from auto_harness_with_tools import introspect_libs, parse_libs_field
from data_classes import DataSetRow, TaskTrace, TokenUsage
from gemma_client import GemmaClient
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox


class IndependentVerifyHarness(AgenticHarness):
    _INFRA = (
        "timed out", "timeoutexpired", "memoryerror", "tclerror",
        "no display name", "resource temporarily unavailable", "permissionerror",
    )
    _MARKER = "__VERIFY_JSON__"

    def _is_infra(self, text: str) -> bool:
        low = (text or "").lower()
        return any(m in low for m in self._INFRA)

    def _split_future(self, code: str) -> tuple[list[str], str]:
        fut, rest = [], []
        for line in code.splitlines():
            (fut if line.strip().startswith("from __future__ import") else rest).append(line)
        return fut, "\n".join(rest)

    def _gen(self, client: GemmaClient, prompt: str, trace: TaskTrace) -> str:
        if trace.turns_used >= 4:
            return ""
        trace.turns_used += 1
        return client.generate(prompt, usage=trace.usage)

    def _parse_verdict(self, text: str) -> str:
        for line in text.splitlines():
            up = line.upper()
            if "VERDICT" in up:
                tail = up.split("VERDICT", 1)[1][:40]
                for tag in ("SOLUTION_DEFECT", "TEST_DEFECT", "INFRA_FAILURE", "BOTH"):
                    if tag in tail:
                        return tag
        return "UNKNOWN"

    def _verify(self, solution: str, tests: str) -> dict:
        if not solution.strip():
            return {"status": "solution_syntax_error", "ran": 0, "failed": 0, "output": "Empty solution."}
        try:
            compile(solution, "<solution>", "exec")
        except Exception as exc:
            return {"status": "solution_syntax_error", "ran": 0, "failed": 0, "output": str(exc)}

        fut_s, body_s = self._split_future(solution)
        pre = "\n".join(dict.fromkeys(fut_s)) + "\nimport os\nos.environ.setdefault('MPLBACKEND', 'Agg')\n"
        ok_sol, out_sol = run_python_sandbox(pre + body_s, timeout_sec=6)
        if not ok_sol:
            st = "infra_failure" if self._is_infra(out_sol) else "solution_load_error"
            return {"status": st, "ran": 0, "failed": 0, "output": out_sol[-2500:]}

        if not tests.strip():
            return {"status": "invalid_verification", "ran": 0, "failed": 0, "output": "Empty tests."}
        try:
            compile(tests, "<tests>", "exec")
        except Exception as exc:
            return {"status": "invalid_verification", "ran": 0, "failed": 0, "output": str(exc)}

        fut_t, body_t = self._split_future(tests)
        header = (
            "\n".join(dict.fromkeys(fut_s + fut_t)) + "\n"
            "import os, unittest\nos.environ.setdefault('MPLBACKEND', 'Agg')\n"
            "unittest.main = lambda *a, **k: None\n"
        )
        runner = (
            "\nimport io as _io, json as _json, sys as _sys, unittest as _ut\n"
            "_suite = _ut.defaultTestLoader.loadTestsFromModule(_sys.modules[__name__])\n"
            "_buf = _io.StringIO()\n"
            "_res = _ut.TextTestRunner(stream=_buf, verbosity=2).run(_suite)\n"
            "_data = {'ran': _res.testsRun, 'failed': len(_res.failures) + len(_res.errors), "
            "'output': _buf.getvalue()[-3000:]}\n"
            "print('__VERIFY_JSON__' + _json.dumps(_data))\n"
        )
        _, out = run_python_sandbox(header + body_s + "\n\n" + body_t + runner, timeout_sec=10)
        idx = out.rfind(self._MARKER)
        if idx == -1:
            st = "infra_failure" if self._is_infra(out) else "invalid_verification"
            return {"status": st, "ran": 0, "failed": 0, "output": out[-2500:]}
        try:
            data = json.loads(out[idx + len(self._MARKER):].splitlines()[0])
        except Exception:
            return {"status": "invalid_verification", "ran": 0, "failed": 0, "output": out[-2500:]}
        if self._is_infra(data.get("output", "")):
            return {"status": "infra_failure", "ran": data["ran"], "failed": data["failed"], "output": data["output"]}
        if data.get("ran", 0) <= 0:
            return {"status": "invalid_verification", "ran": 0, "failed": 0, "output": "Zero tests executed."}
        st = "passed" if data["failed"] == 0 else "failed"
        return {"status": st, "ran": data["ran"], "failed": data["failed"], "output": data["output"]}

    def _repair_once(self, client, trace, spec, lib_info, solution, diagnosis) -> str:
        prompt = (
            "Repair the Python solution to fix ONLY the confirmed specification defects below.\n"
            "Preserve working logic and follow exact input/return types, strings, labels, and exceptions.\n"
            "Return ONLY one ```python ... ``` block.\n\n"
            f"SPECIFICATION:\n{spec}\n\nAVAILABLE APIs:\n{lib_info}\n\n"
            f"CURRENT SOLUTION:\n```python\n{solution}\n```\n\nCONFIRMED DEFECTS:\n{diagnosis}\n"
        )
        return extract_python_code(self._gen(client, prompt, trace))

    def _triage_and_repair(self, client, trace, spec, lib_info, solution, tests, res) -> str:
        prompt = (
            "Compare the test failures strictly against the original specification.\n"
            "If failures are caused by wrong/over-specified tests or environment issues, reply ONLY:\n"
            "VERDICT: NO_REPAIR\n"
            "If there is a genuine solution defect violating the specification, reply:\n"
            "VERDICT: REPAIR\nfollowed by ONE complete ```python ... ``` block fixing ONLY that defect.\n\n"
            f"SPECIFICATION:\n{spec}\n\nAVAILABLE APIs:\n{lib_info}\n\n"
            f"SOLUTION:\n```python\n{solution}\n```\n\nTESTS:\n```python\n{tests}\n```\n\n"
            f"FAILURE OUTPUT:\n{res['output']}\n"
        )
        raw = self._gen(client, prompt, trace)
        up = raw.upper()
        if "NO_REPAIR" in up or "REPAIR" not in up:
            return solution
        cand = extract_python_code(raw)
        if not cand:
            return solution
        res2 = self._verify(cand, tests)
        if res2["status"] == "passed" or (res2["status"] == "failed" and res2["failed"] < res["failed"]):
            return cand
        return solution

    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="IndependentVerifyHarness")
        libs = parse_libs_field(row.libs)
        lib_info = (introspect_libs(row.libs, row.instruction_prompt) or "")[:2200]
        spec = row.instruction_prompt

        sol_prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task.\n"
            "Check exact input types, return types/structures, exact titles/labels, explicit exceptions only, "
            "and statistical conventions (e.g., pandas vs numpy ddof).\n"
            f"Libraries: {libs}\nAPI REFERENCE:\n{lib_info}\n\nTASK:\n{spec}\n\n"
            "Return ONLY one ```python ... ``` block."
        )
        solution = extract_python_code(self._gen(client, sol_prompt, trace))

        test_prompt = (
            "Write an independent unittest verification suite using ONLY the specification below.\n"
            "Define ONE unittest.TestCase subclass with 4-6 concise test_* methods.\n"
            "Rules: test ONLY explicitly stated requirements (types, values, labels, required exceptions); "
            "do NOT invent unstated constraints; assume target functions are already in global scope; "
            "do NOT call unittest.main(); use tempfile.TemporaryDirectory() for files.\n"
            f"Libraries: {libs}\nAPI REFERENCE:\n{lib_info}\n\nSPECIFICATION:\n{spec}\n\n"
            "Return ONLY one ```python ... ``` block."
        )
        tests = extract_python_code(self._gen(client, test_prompt, trace))
        res = self._verify(solution, tests)

        if res["status"] in ("solution_syntax_error", "solution_load_error"):
            cand = self._repair_once(client, trace, spec, lib_info, solution, res["output"])
            if cand:
                res2 = self._verify(cand, tests)
                if res2["status"] not in ("solution_syntax_error", "solution_load_error"):
                    solution, res = cand, res2
            if res["status"] == "failed":
                solution = self._triage_and_repair(client, trace, spec, lib_info, solution, tests, res)
        elif res["status"] == "invalid_verification":
            regen_prompt = (
                f"{test_prompt}\n\nPrevious verification suite failed to run cleanly ({res['output'][:400]}). "
                "Produce a valid, minimal unittest.TestCase subclass."
            )
            tests = extract_python_code(self._gen(client, regen_prompt, trace))
            res = self._verify(solution, tests)
            if res["status"] == "failed":
                solution = self._triage_and_repair(client, trace, spec, lib_info, solution, tests, res)
        elif res["status"] == "failed":
            triage_prompt = (
                "Diagnose the test failures strictly against the original specification.\n"
                "First line MUST be one of:\n"
                "VERDICT: SOLUTION_DEFECT\nVERDICT: TEST_DEFECT\nVERDICT: INFRA_FAILURE\nVERDICT: BOTH\n"
                "Then list ONLY confirmed genuine solution defects violating the spec (if any).\n\n"
                f"SPECIFICATION:\n{spec}\n\nSOLUTION:\n```python\n{solution}\n```\n\n"
                f"TESTS:\n```python\n{tests}\n```\n\nFAILURE OUTPUT:\n{res['output']}\n"
            )
            triage = self._gen(client, triage_prompt, trace)
            verdict = self._parse_verdict(triage)
            if verdict in ("SOLUTION_DEFECT", "BOTH"):
                cand = self._repair_once(client, trace, spec, lib_info, solution, triage)
                if cand:
                    res2 = self._verify(cand, tests)
                    improved = res2["status"] == "passed" or (
                        res2["status"] == "failed" and (
                            res2["failed"] < res["failed"]
                            or (verdict == "BOTH" and res2["failed"] <= res["failed"] and res2["output"] != res["output"])
                        )
                    )
                    if improved:
                        solution = cand

        trace.final_solution = solution
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
