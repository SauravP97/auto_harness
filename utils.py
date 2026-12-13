# ---------------------------------------------------------------------------
# 1. Shared Utilities Available to Generated Harnesses
# ---------------------------------------------------------------------------
import ast
import re
import os
import tempfile
from pathlib import Path
import subprocess
import sys


def extract_python_code(text: str) -> str:
    """Extract the best Python code block from a model completion."""
    if not text:
        return ""
    blocks = re.findall(
        r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE
    )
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


def run_python_sandbox(code: str, timeout_sec: int = 10) -> tuple[bool, str]:
    """Run candidate code in an isolated temp dir subprocess. Returns (ok, error_excerpt)."""
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError (line {exc.lineno}): {exc.msg}"

    env = {**os.environ, "MPLBACKEND": "Agg"}
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "check.py"
        p.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(p)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, f"TimeoutError: exceeded {timeout_sec}s"
        if proc.returncode == 0:
            return True, ""
        err = (proc.stderr or proc.stdout).strip()
        return False, "\n".join(err.splitlines()[-10:])[:1000]
