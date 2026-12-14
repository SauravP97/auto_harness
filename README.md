# auto-harness (Automated Agentic Harness Evolution)

This package automatically designs and evaluates Python coding-agent harnesses for the **BigCodeBench-Hard** benchmark. It uses a stronger model as an architect to generate candidate `AgenticHarness` subclasses, a target model to solve development tasks, and a hill-climbing loop to keep the candidate that achieves the highest pass rate.

The included sample run evolved four harnesses over a 20-task development slice. The best result reached **20% Pass@1**, improving from the 15% seed harness.

![Automated agentic harness improvement across generations](media/harness_progress.png)

## How It Works

1. A seed harness sends one prompt to the target model and extracts the Python solution.
2. The target model is evaluated on a development slice from BigCodeBench-Hard.
3. The architect model receives the current best harness and the failure summary.
4. It proposes a new harness constrained to:
   - the `AgenticHarness.solve()` interface;
   - at most four model calls per task;
   - Python sandbox verification; and
   - no access to `row.test`, which prevents test leakage.
5. Generated code is syntax-checked, dynamically imported, instantiated, and smoke-tested.
6. The candidate is scored in parallel batches. It replaces the current best only when it strictly improves the pass rate.

## Package Files

| File | Purpose |
| --- | --- |
| `auto_harness.py` | Core generator, dynamic loader, validation, scoring, and hill-climbing loop |
| `harness_interface.py` | Abstract `AgenticHarness` interface |
| `data_classes.py` | Dataset-row, trace, token-usage, execution, and score dataclasses |
| `gemma_client.py` | Google GenAI client with retry handling and token accounting |
| `utils.py` | Python code extraction and temporary-directory sandbox execution |
| `model_evaluation.py` | Standalone BigCodeBench-Hard evaluation entry point |
| `auto_harness_runner.ipynb` | Interactive end-to-end harness evolution notebook |
| `client_runner.ipynb` | Lightweight client/API smoke-test notebook |
| `generated_harnesses/` | Generated candidates and evaluation artifacts |

## Requirements

- Python 3.10 or later
- A Google GenAI API key
- Access to the `bigcode/bigcodebench-hard` dataset

The package imports these third-party libraries:

```text
google-genai
datasets
python-dotenv
```

Install them in the Python environment you plan to use:

```bash
python -m pip install google-genai datasets python-dotenv
```

Set one of the supported API-key environment variables:

```bash
export GEMINI_API_KEY="your-api-key"
# or
export GOOGLE_API_KEY="your-api-key"
```

You can place either variable in a `.env` file; `GemmaClient` and the notebooks load environment variables through `python-dotenv`.

## Quick Start

Run the evolution workflow from this directory:

```bash
cd "BigCodeBenach_Evaluate/auto_harness"
jupyter lab auto_harness_runner.ipynb
```

The notebook:

- loads BigCodeBench-Hard;
- filters tasks whose imports are available in the environment;
- uses a 20-task shuffled development slice;
- defines a benchmark grader;
- runs three generations; and
- writes the winner to `generated_harnesses/best_harness.py`.

The core workflow is equivalent to:

```python
from dotenv import load_dotenv
from datasets import load_dataset

from auto_harness import AutoHarnessGenerator
from data_classes import DataSetRow, TaskTrace
from gemma_client import GemmaClient
from utils import run_python_sandbox

load_dotenv()

dataset = load_dataset(
    "bigcode/bigcodebench-hard",
    split="v0.1.4",
).shuffle()

runnable_rows = [
    DataSetRow(
        task_id=row["task_id"],
        instruction_prompt=row["instruct_prompt"],
        libs=row["libs"],
        test=row["test"],
    )
    for row in dataset
]


def grade_row(row: DataSetRow, trace: TaskTrace) -> tuple[bool, str]:
    script = (
        f"{trace.final_solution}\n\n"
        f"{row.test}\n\n"
        "if __name__ == '__main__':\n"
        "    import unittest\n"
        "    unittest.main(verbosity=1)\n"
    )
    return run_python_sandbox(script, timeout_sec=20)


target_client = GemmaClient(
    model="gemini-3.5-flash-lite",
    rpm_delay=1.0,
)
architect_client = GemmaClient(
    model="gemini-3.8-flash",
    rpm_delay=1.0,
)

generator = AutoHarnessGenerator(
    architect_client,
    work_dir="./generated_harnesses",
)

best_harness, best_path, best_score = generator.evolve(
    target_client=target_client,
    dev_rows=runnable_rows[:20],
    grade_fn=grade_row,
    generations=3,
    batch_size=3,
)

print(
    f"Winner: {best_harness.__class__.__name__}"
    f" ({best_path}) -> {100 * best_score:.1f}%"
)
```

## Harness Interface

Every generated harness must implement `AgenticHarness.solve()`:

```python
from abc import ABC, abstractmethod

from gemma_client import GemmaClient
from data_classes import DataSetRow, TaskTrace


class AgenticHarness(ABC):
    @abstractmethod
    def solve(
        self,
        client: GemmaClient,
        row: DataSetRow,
    ) -> TaskTrace:
        pass
```

The harness may use:

- `row.task_id`
- `row.instruction_prompt`
- `row.libs`
- `client.generate(...)`
- `run_python_sandbox(...)`
- `extract_python_code(...)`

It must not read or execute `row.test`. The generator rejects generated source containing `row.test` and then asks the architect to repair the candidate.

## Evaluation Entry Point

Start the evaluation by running [auto_harness_runner.ipynb](auto_harness_runner.ipynb). The notebook is the primary end-to-end entry point:

- loads and shuffles the `bigcode/bigcodebench-hard` dataset;
- identifies tasks that are runnable with the libraries installed in the active environment;
- converts dataset rows into `DataSetRow` objects;
- defines a benchmark grader using `run_python_sandbox`;
- creates target and architect `GemmaClient` instances; and
- runs `AutoHarnessGenerator.evolve()` and records the best harness.

Open the notebook from this package directory:

```bash
cd "BigCodeBenach_Evaluate/auto_harness"
jupyter lab auto_harness_runner.ipynb
```

The example run uses a shuffled 20-task development slice and three generations. Adjust `runnable_rows[:20]` and `generations=3` in the evolution cell to change the evaluation scope.

For a plain, one-shot BigCodeBench-Hard evaluation without harness evolution, run `model_evaluation.py`. It writes resumable JSONL/JSON artifacts under `runs/`.

```bash
python model_evaluation.py \
  --model gemma-4-26b-a4b-it \
  --split v0.1.4 \
  --limit 20 \
  --rpm-delay 1.0
```

Options:

| Option | Default | Description |
| --- | --- | --- |
| `--model` | `gemma-4-26b-a4b-it` | Google GenAI model ID |
| `--split` | `v0.1.4` | BigCodeBench-Hard dataset split |
| `--limit` | `0` | Number of tasks to evaluate; `0` evaluates all tasks |
| `--rpm-delay` | `1.0` | Delay in seconds before model calls |

The evaluator:

- skips task IDs already present in the samples file;
- writes samples, traces, and a summary under `runs/`;
- records prompt/output tokens and API-call counts; and
- calculates average latency and final smoke-pass rate.

## Generated Results

The recorded 20-task evolution produced:

| Generation | Harness | Pass@1 |
| ---: | --- | ---: |
| 0 | `OneShotHarness` | 15% |
| 1 | `SelfTestRepairHarness` | 15% |
| 2 | `PreCodeVerifyHarness` | 20% |
| 3 | `DualCandidateVerifyHarness` | 20% |

The final search selected `PreCodeVerifyHarness` as the best candidate. Its source is copied to:

```text
generated_harnesses/best_harness.py
```

The evolution loop writes:

| Artifact | Contents |
| --- | --- |
| `gen00_seed.py` | Baseline one-shot harness |
| `gen01_candidate.py` through `gen03_candidate.py` | Generated challengers |
| `best_harness.py` | Current best harness |
| `scores.jsonl` | One append-only score record per evaluated harness |
| `leaderboard.json` | Sorted leaderboard and aggregate candidate count |
| `progress.json` | Candidate names and scores in evaluation order |
| `harness_progress.png` | Generated Pass@1 improvement chart |

## Reproducibility and Safety

- Generated candidates are evaluated in `ThreadPoolExecutor` batches.
- Sandbox runs use a temporary directory and a subprocess timeout.
- Grader failures are summarized before the next generation is requested.
- The score is the fraction of development tasks passed:

  ```text
  score = passed_tasks / total_tasks
  ```

- Only a strict pass-rate improvement replaces the best harness.
- Harness generation retries syntax, contract, and smoke-test failures up to three times.
- The sandbox is intended for development isolation, not for securely executing untrusted code.

## Running an Existing Harness

Use `load_and_validate()` to import and smoke-test a generated file:

```python
from pathlib import Path

from auto_harness import AutoHarnessGenerator
from gemma_client import GemmaClient

architect = GemmaClient(model="gemini-3.8-flash")
generator = AutoHarnessGenerator(architect)

harness = generator.load_and_validate(
    Path("generated_harnesses/best_harness.py"),
    smoke_test=True,
)

print(harness.__class__.__name__)
```