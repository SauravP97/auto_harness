# ---------------------------------------------------------------------------
# Google GenAI client wrapper with retry & exact token accounting
# ---------------------------------------------------------------------------

from __future__ import annotations

import os
import time

from google import genai
from google.genai import types
from data_classes import TokenUsage


class GemmaClient:
    def __init__(self, model: str, rpm_delay: float = 0.5, max_retries: int = 5):
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "Missing API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment."
            )

        print(f"Used API Key: {api_key[:7]}...{api_key[-5:]}")
        self.client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(api_version="v1beta")
        )
        self.model = model
        self.rpm_delay = rpm_delay
        self.max_retries = max_retries

    def generate(
        self,
        prompt: str,
        usage: TokenUsage | None = None,
        temperature: float = 1.0,
        max_output_tokens: int = 8192,
    ) -> str:
        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                if self.rpm_delay > 0:
                    time.sleep(self.rpm_delay)
                print(
                    f"Calling {self.model} | Prompt: {prompt[:min(50, len(prompt) - 1)]}..."
                )
                print(f"Output Token limit: {max_output_tokens}")
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                if usage:
                    um = getattr(resp, "usage_metadata", None)
                    pt = int(getattr(um, "prompt_token_count", 0) or 0)
                    ot = int(getattr(um, "candidates_token_count", 0) or 0)
                    usage.add(pt, ot)

                fr = (
                    getattr(resp.candidates[0], "finish_reason", None)
                    if resp.candidates
                    else None
                )
                if fr is not None and "MAX_TOKENS" in str(fr):
                    tt = int(getattr(um, "thoughts_token_count", 0) or 0) if um else 0
                    ot = int(getattr(um, "candidates_token_count", 0) or 0) if um else 0
                    print(
                        f"  [warn] Truncated by MAX_TOKENS (model={self.model}, thought_tok={tt}, out_tok={ot}, cap={max_output_tokens})"
                    )

                return resp.text or ""
            except Exception as exc:
                last_err = exc
                backoff = min(60.0, 2.0 ** (attempt + 1))
                print(
                    f"  [retry {attempt+1}/{self.max_retries}] (model: {self.model}) {type(exc).__name__}: {exc} (sleep {backoff:.1f}s)"
                )
                time.sleep(backoff)
        raise RuntimeError(
            f"API call failed after {self.max_retries} retries: {last_err}"
        )
