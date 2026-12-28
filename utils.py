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
    """Extract Python code safely even when the code itself contains embedded ```python strings."""
    if not text:
        return ""
    lines = text.splitlines()
    open_idxs = [
        i
        for i, ln in enumerate(lines)
        if re.match(r"^\s*`{3,}(?:python|py)?\s*$", ln, flags=re.IGNORECASE)
    ]
    close_idxs = [i for i, ln in enumerate(lines) if re.match(r"^\s*`{3,}\s*$", ln)]

    candidates: list[str] = []
    if open_idxs and close_idxs:
        for oi in open_idxs:
            for ci in reversed(close_idxs):
                if ci > oi:
                    candidates.append("\n".join(lines[oi + 1 : ci]).strip())
    candidates.append(text.strip())

    valid = []
    for cand in candidates:
        if not cand:
            continue
        try:
            ast.parse(cand)
            valid.append(cand)
        except SyntaxError:
            pass
    if valid:
        return max(valid, key=len)
    return candidates[0] if candidates else text.strip()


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
            return True, proc.stdout.strip()
        err = (proc.stderr or proc.stdout).strip()
        return False, "\n".join(err.splitlines()[-10:])[:1000]
