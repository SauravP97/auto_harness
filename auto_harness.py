"""Minimal Auto-Harness Generator conforming to the AgenticHarness(ABC) interface.

Core contract:
    class AgenticHarness(ABC):
        @abstractmethod
        def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
            pass

Drop this into your project (or swap the dataclass/client imports with your own
existing definitions of `GemmaClient`, `DataSetRow`, and `TaskTrace`).
"""

from __future__ import annotations

import json
import ast
import importlib.util
import inspect
import textwrap
from pathlib import Path
from typing import Callable
from datetime import datetime, timezone
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor

from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow, HarnessScoreRecord
from harness_interface import AgenticHarness
from utils import extract_python_code

# ---------------------------------------------------------------------------
# Minimal Seed Harness (Generation 0)
# ---------------------------------------------------------------------------

SEED_HARNESS_CODE = """
from gemma_client import GemmaClient
from data_classes import TaskTrace, TokenUsage, DataSetRow
from harness_interface import AgenticHarness
from utils import extract_python_code, run_python_sandbox
import time


class OneShotHarness(AgenticHarness):
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        t0 = time.time()
        trace = TaskTrace(task_id=row.task_id, model=client.model, harness_name="OneShotHarness")
        prompt = (
            "Write a complete, self-contained Python solution (with all imports) for the task below.\\n"
            "Return ONLY one ```python ... ``` block.\\n\\n"
            f"{row.instruction_prompt}\\n"
        )
        raw = client.generate(prompt, usage=trace.usage)
        trace.final_solution = extract_python_code(raw)
        trace.turns_used = 1
        trace.latency_sec = round(time.time() - t0, 2)
        return trace
"""


# ---------------------------------------------------------------------------
# Basic Auto-Harness Generator + Dynamic Loader + Simple Keep-Best Loop
# ---------------------------------------------------------------------------


class AutoHarnessGenerator:
    """Generates, validates, loads, and iteratively improves AgenticHarness subclasses."""

    def __init__(
        self,
        architect_client: GemmaClient,
        work_dir: str | Path = "./generated_harnesses",
    ):
        self.architect = architect_client
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.scores_path = self.work_dir / "scores.jsonl"
        self.leaderboard_path = self.work_dir / "leaderboard.json"
        self.progress_path = self.work_dir / "progress.json"

    def save_score(self, record: HarnessScoreRecord) -> None:
        """Append record to scores.jsonl and refresh sorted leaderboard.json."""
        if not record.timestamp_utc:
            record.timestamp_utc = datetime.now(timezone.utc).isoformat()
        with self.scores_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record)) + "\n")

        all_records = [
            json.loads(line)
            for line in self.scores_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        progress = [
            {
                "class_name": r["class_name"],
                "score": r["score"],
            }
            for r in all_records
        ]
        self.progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
        ranked = sorted(
            all_records,
            key=lambda r: (r["score"], -r["avg_output_tokens"]),
            reverse=True,
        )
        leaderboard = {
            "best": ranked[0] if ranked else None,
            "total_evaluated": len(ranked),
            "ranked_candidates": ranked,
        }
        self.leaderboard_path.write_text(
            json.dumps(leaderboard, indent=2), encoding="utf-8"
        )

    def _build_meta_prompt(
        self, parent_code: str, failure_summary: str, improvement_goal: str
    ) -> str:
        return textwrap.dedent(f"""
            You are an AI engineer designing a better Python `AgenticHarness` subclass to
            improve a small language model's coding accuracy on a benchmark.

            === REQUIRED INTERFACE (MUST MATCH EXACTLY) ===
            
            from gemma_client import GemmaClient
            from data_classes import TaskTrace, TokenUsage, DataSetRow
            from harness_interface import AgenticHarness
            from utils import extract_python_code, run_python_sandbox

            ## AgenticHarness interface:

                class AgenticHarness(ABC):

                @abstractmethod
                def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
                    pass
        
            Define ONE concrete subclass of `AgenticHarness` implementing:
                def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
                    ...

            Available fields & methods:
              - `row.task_id: str`, `row.instruction_prompt: str`, `row.libs: list[str]`
                (NEVER read or execute `row.test` inside `solve` — that would leak ground truth!)
              - `client.model: str`
              - `client.generate(prompt: str, usage: TokenUsage | None = None, max_output_tokens: int = 8192) -> str`
              - `run_python_sandbox(code: str, timeout_sec: int = 10) -> tuple[bool, str]`
              - `extract_python_code(text: str) -> str`
              - Keep total `client.generate(...)` calls <= 4 per task.

            === CURRENT BEST HARNESS ===
            ```python
            {parent_code}
            ```

            === OBSERVED FAILURES ON DEV SET ===
            {failure_summary or "No failures logged yet."}

            === GOAL FOR THIS NEW HARNESS ===
            {improvement_goal}

            Keep the generated harness concise (~60-120 lines), clean, and free of verbose comments.
            Return ONLY one complete, runnable ```python ... ``` code block.
        """).strip()

    def load_and_validate(
        self, harness_path: Path, smoke_test: bool = True
    ) -> AgenticHarness:
        """AST-check, import, instantiate the AgenticHarness subclass, and smoke-test it."""
        source = harness_path.read_text(encoding="utf-8")
        ast.parse(source)
        if "row.test" in source:
            raise ValueError(
                "Leakage check failed: generated harness must never reference `row.test`."
            )

        spec = importlib.util.spec_from_file_location(
            harness_path.stem, str(harness_path)
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module from {harness_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        subclasses = [
            obj
            for _, obj in inspect.getmembers(mod, inspect.isclass)
            if issubclass(obj, AgenticHarness)
            and obj is not AgenticHarness
            and obj.__module__ == mod.__name__
        ]
        if not subclasses:
            raise ValueError(
                "No concrete subclass of `AgenticHarness` found in generated file."
            )

        harness = subclasses[-1]()

        if smoke_test:

            class _MockClient:
                model = "mock-model"

                def generate(
                    self,
                    prompt: str,
                    usage: TokenUsage | None = None,
                    max_output_tokens: int = 1024,
                ) -> str:
                    if usage is not None:
                        usage.add(10, 10)
                    return "```python\ndef task_func(x):\n    return x + 1\n```"

            dummy_row = DataSetRow(
                task_id="Smoke/0",
                instruction_prompt="Write task_func(x) returning x + 1.",
                libs='["math"]',
                test="",
            )
            trace = harness.solve(_MockClient(), dummy_row)  # type: ignore[arg-type]
            if not isinstance(trace, TaskTrace) or not trace.final_solution.strip():
                raise ValueError(
                    "Smoke test failed: `solve()` must return a TaskTrace with non-empty `final_solution`."
                )

        return harness

    def generate(
        self,
        name: str,
        parent_code: str,
        failure_summary: str,
        improvement_goal: str,
        max_fix_retries: int = 3,
    ) -> tuple[AgenticHarness, Path]:
        """Generate a new AgenticHarness file, auto-fixing syntax/contract errors up to max_fix_retries."""
        out_path = self.work_dir / f"{name}.py"
        goal = improvement_goal
        last_err: Exception | None = None

        for attempt in range(1, max_fix_retries + 1):
            prompt = self._build_meta_prompt(parent_code, failure_summary, goal)

            raw = self.architect.generate(prompt, max_output_tokens=32768)
            code = extract_python_code(raw)
            out_path.write_text(code, encoding="utf-8")
            try:
                harness = self.load_and_validate(out_path, smoke_test=True)
                return harness, out_path
            except Exception as exc:
                last_err = exc
                print(
                    f"  [validation retry {attempt}/{max_fix_retries}] {type(exc).__name__}: {exc}"
                )
                goal = f"Previous code failed validation ({type(exc).__name__}: {exc}). Fix it while achieving: {improvement_goal}"

        raise RuntimeError(
            f"Failed to generate a valid AgenticHarness after {max_fix_retries} tries: {last_err}"
        )

    def evolve(
        self,
        target_client: GemmaClient,
        dev_rows: list[DataSetRow],
        grade_fn: Callable[[DataSetRow, TaskTrace], tuple[bool, str]],
        generations: int = 3,
        goals: list[str] | None = None,
        batch_size: int = 3,
    ) -> tuple[AgenticHarness, Path, float]:
        """Minimal hill-climbing loop: evaluate seed -> generate challenger -> keep best."""
        goals = goals or [
            "Generate 3 concise self-tests for `task_func`, run the solution in `run_python_sandbox`, and do 1 error-guided repair if it fails.",
            "Add a pre-coding step that checks required imports, edge cases, and exact return types before generating code, then verify & repair in `run_python_sandbox`.",
            "Generate 2 candidate solutions, test both against self-generated edge-case assertions in `run_python_sandbox`, and repair the stronger candidate if neither passes.",
        ]

        def _eval_single_row(
            harness: AgenticHarness, row: DataSetRow
        ) -> tuple[DataSetRow, TaskTrace, bool, str]:
            try:
                trace = harness.solve(target_client, row)
                ok, err = grade_fn(row, trace)
                return row, trace, ok, err
            except Exception as exc:
                fallback = TaskTrace(
                    task_id=row.task_id,
                    model=getattr(target_client, "model", "unknown"),
                    harness_name=harness.__class__.__name__,
                    error_history=[f"{type(exc).__name__}: {exc}"],
                )
                return (
                    row,
                    fallback,
                    False,
                    f"HarnessCrash: {type(exc).__name__}: {exc}",
                )

        def score_harness(harness: AgenticHarness) -> tuple[float, str]:
            passed, failures = 0, []
            print("Started Harness Scoring on the dataset")
            traces = []
            failed_tasks = []
            workers = max(1, batch_size)

            # Evaluate in parallel batches of `batch_size` (preserves deterministic order per batch)
            for start in range(0, len(dev_rows), workers):
                batch = dev_rows[start : start + workers]
                with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                    futures = [
                        pool.submit(_eval_single_row, harness, row) for row in batch
                    ]
                    batch_results = [fut.result() for fut in futures]

                for row, trace, ok, err in batch_results:
                    traces.append(trace)
                    passed += int(ok)
                    if not ok:
                        failed_tasks.append(
                            {"task_id": row.task_id, "error": err[:250]}
                        )
                        if len(failures) < 5:
                            failures.append(
                                f"- {row.task_id} (libs={row.libs}): {err[:250]}"
                            )
                print(
                    f"batch {start + len(batch)}/{len(dev_rows)} done "
                    f"| running pass={passed}/{start + len(batch)}"
                )

            n = max(1, len(dev_rows))
            score = round(passed / n, 4)

            record = HarnessScoreRecord(
                class_name=harness.__class__.__name__,
                target_model=getattr(target_client, "model", "unknown"),
                goals=goals,
                passed=passed,
                total=len(dev_rows),
                score=score,
                avg_api_calls=round(sum(t.usage.api_calls for t in traces) / n, 2),
                avg_output_tokens=round(
                    sum(t.usage.output_tokens for t in traces) / n, 1
                ),
                avg_latency_sec=round(sum(t.latency_sec for t in traces) / n, 2),
                failed_tasks=failed_tasks,
            )
            self.save_score(record)

            return score, "\n".join(failures)

        # Generation 0: Seed baseline
        best_path = self.work_dir / "gen00_seed.py"
        best_path.write_text(SEED_HARNESS_CODE, encoding="utf-8")
        best_harness = self.load_and_validate(best_path)
        best_score, best_failures = score_harness(best_harness)
        print(
            f"[gen00_seed] score={100*best_score:.1f}% ({best_path.name}) =========================="
        )

        # Generations 1..N: Propose -> Validate -> Evaluate -> Keep Best
        for gen in range(1, generations + 1):
            cand_name = f"gen{gen:02d}_candidate"
            goal = goals[(gen - 1) % len(goals)]
            print(f"\nGenerating {cand_name} (goal: {goal[:70]}...)")
            cand_harness, cand_path = self.generate(
                name=cand_name,
                parent_code=best_path.read_text(encoding="utf-8"),
                failure_summary=best_failures,
                improvement_goal=goal,
            )
            cand_score, cand_failures = score_harness(cand_harness)
            print(
                f"[{cand_name}] score={100*cand_score:.1f}% (best={100*best_score:.1f}%) =========================="
            )

            if cand_score > best_score:
                best_harness, best_path, best_score, best_failures = (
                    cand_harness,
                    cand_path,
                    cand_score,
                    cand_failures,
                )
                (self.work_dir / "best_harness.py").write_text(
                    best_path.read_text(encoding="utf-8"), encoding="utf-8"
                )
                print(f"  >>> NEW BEST: {cand_name} ({100*best_score:.1f}%)")

        return best_harness, best_path, best_score
