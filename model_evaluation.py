# ---------------------------------------------------------------------------
# Code extraction, safe subprocess execution & live API introspection
# ---------------------------------------------------------------------------


from __future__ import annotations

import argparse
import ast
import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from datasets import load_dataset
from gemma_client import GemmaClient
from data_classes import TaskTrace
from dotenv import load_dotenv


def extract_python_code(text: str) -> str:
    """Extract the best Python code block from a model completion."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the longest syntactically valid block, else the last block
        valid = []
        for b in blocks:
            try:
                ast.parse(b)
                valid.append(b.strip())
            except SyntaxError:
                pass
        if valid:
            return max(valid, key=len)
        return blocks[-1].strip()
    return text.strip()


# ---------------------------------------------------------------------------
# Prompt builders & harness strategies
# ---------------------------------------------------------------------------


def build_solve_prompt(instruct_prompt: str, api_context: str = "") -> str:
    api_block = f"\n\nVerified local library signatures:\n```text\n{api_context}\n```\n" if api_context else ""
    return (
        "You are an expert Python software engineer.\n"
        "Write a complete, self-contained Python solution (including all required imports) "
        "that satisfies the specification below.\n"
        "Return ONLY one ```python ... ``` code block with no extra commentary."
        f"{api_block}\n"
        f"Specification:\n{instruct_prompt}\n"
    )


def solve_task(
    client: GemmaClient,
    row: dict[str, Any],
) -> TaskTrace:
    t0 = time.time()
    task_id = row["task_id"]
    instruct_prompt = row["instruct_prompt"]
    libs = row.get("libs") or []
    if isinstance(libs, str):
        try:
            libs = json.loads(libs.replace("'", '"'))
        except Exception:
            libs = []

    trace = TaskTrace(task_id=task_id, model=client.model)

    raw = client.generate(build_solve_prompt(instruct_prompt), trace.usage, temperature=1.0)
    trace.final_solution = extract_python_code(raw)
    trace.turns_used = 1
    trace.latency_sec = round(time.time() - t0, 2)
    return trace


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Gemma + BigCodeBench-Hard Agentic Evaluation Harness")
    parser.add_argument("--model", default="gemma-4-26b-a4b-it", help="Gemma model ID in google-genai API")
    parser.add_argument("--split", default="v0.1.4", help="bigcode/bigcodebench-hard dataset split")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for smoke runs (0 = all 148 tasks)")
    parser.add_argument("--rpm-delay", type=float, default=1.0, help="Seconds to sleep before each API call")
    args = parser.parse_args()

    out_dir = Path.cwd()
    print(f'Current Working directory: {out_dir}')

    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = args.model.replace("/", "--")
    run_name = f"{safe_model}"
    samples_path = out_dir / f"runs/{run_name}_samples.jsonl"
    traces_path = out_dir / f"runs/{run_name}_traces.jsonl"
    summary_path = out_dir / f"runs/{run_name}_summary.json"

    # Resume support: skip already-completed task_ids
    done_ids: set[str] = set()
    if samples_path.exists():
        with samples_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["task_id"])
        print(f"Resuming {run_name}: {len(done_ids)} tasks already completed.")

    ds = load_dataset("bigcode/bigcodebench-hard", split=args.split)
    if args.limit > 0:
        print(f'Limited Dataset to be evaluated to: {args.limit}')
        ds = ds.select(range(min(args.limit, len(ds))))

    client = GemmaClient(model=args.model, rpm_delay=args.rpm_delay)
    print(f"Running {len(ds)} BigCodeBench-Hard tasks | model={args.model}")

    for idx, row in enumerate(ds, start=1):
        tid = row["task_id"]
        if tid in done_ids:
            continue
        trace = solve_task(client, row)
        with samples_path.open("a", encoding="utf-8") as sf:
            sf.write(json.dumps({"task_id": tid, "solution": trace.final_solution}) + "\n")
        with traces_path.open("a", encoding="utf-8") as tf:
            tf.write(json.dumps(asdict(trace)) + "\n")
        print(
            f"[{idx}/{len(ds)}] {tid} | turns={trace.turns_used} | smoke_ok={trace.final_smoke_ok} "
            f"| out_tok={trace.usage.output_tokens} | calls={trace.usage.api_calls} | {trace.latency_sec}s"
        )

    # Aggregate run summary (essential for equal-compute Accuracy vs. Token plots)
    traces = [json.loads(ln) for ln in traces_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = max(1, len(traces))
    summary = {
        "run_name": run_name,
        "model": args.model,
        "tasks_completed": len(traces),
        "avg_prompt_tokens": round(sum(t["usage"]["prompt_tokens"] for t in traces) / n, 1),
        "avg_output_tokens": round(sum(t["usage"]["output_tokens"] for t in traces) / n, 1),
        "avg_api_calls": round(sum(t["usage"]["api_calls"] for t in traces) / n, 2),
        "avg_latency_sec": round(sum(t["latency_sec"] for t in traces) / n, 2),
        "smoke_pass_rate": round(sum(int(t["final_smoke_ok"]) for t in traces) / n, 4),
        "samples_file": str(samples_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Generation Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()