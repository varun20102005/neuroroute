"""Deterministic mock LLM client for offline runs and automated tests."""

from __future__ import annotations

import hashlib
import json
from typing import Callable, Mapping

from neuroroute.clients.base import GenerationResult
from neuroroute.config import AppConfig

_TIER_BASE_LATENCY_MS: dict[str, float] = {
    "small": 195.0,
    "mid": 480.0,
    "large": 890.0,
    "verifier": 620.0,
}


def _estimate_tokens(text: str) -> int:
    """Approximate token count deterministically without external tokenizers."""
    words = len(text.split())
    return max(1, int(round(words * 1.35)))


def _deterministic_jitter(key: str, span: float) -> float:
    """Compute a stable pseudo-random offset in [0, span] from a string key."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    ratio = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
    return ratio * span


def _default_canned_text(prompt: str, model_key: str, temperature: float) -> str:
    """Return a deterministic canned response tailored to prompt intent."""
    lower = prompt.lower()
    if "query_type" in lower and "json" in lower:
        if any(tok in lower for tok in ("calculate", "sum", "+", "*", "solve", "math")):
            qtype, needs_ret = "math", False
        elif "passage" in lower or "document" in lower or "context" in lower:
            qtype, needs_ret = "document_question", True
        else:
            qtype, needs_ret = "simple_factual", False
        return json.dumps({"query_type": qtype, "needs_retrieval": needs_ret})

    if "verdict" in lower and ("supported" in lower or "verify" in lower):
        return json.dumps(
            {
                "verdict": "supported",
                "score": 0.91,
                "reason": "Mock verifier confirmed response consistency.",
            }
        )

    if any(tok in lower for tok in ("calculate", "what is", "+", "-", "*", "/")):
        if any(ch.isdigit() for ch in lower):
            return "The computed result is 42."

    if "capital of france" in lower:
        return "Paris"

    digest = hashlib.sha256(f"{model_key}:{temperature:.2f}:{prompt}".encode("utf-8")).hexdigest()[:8]
    return f"[mock:{model_key}:t={temperature:.2f}:{digest}] Deterministic answer for: {prompt[:80]}"


class MockClient:
    """Deterministic offline client implementing the common LLMClient interface."""

    provider = "mock"

    def __init__(
        self,
        config: AppConfig,
        *,
        canned_responses: Mapping[str, str] | None = None,
        response_fn: Callable[[str, str, float, int], str] | None = None,
    ) -> None:
        self._config = config
        self._canned_responses = dict(canned_responses or {})
        self._response_fn = response_fn

    def _resolve_model_name(self, model_key: str) -> str:
        spec = self._config.models.get(model_key)
        if spec is None:
            return f"mock-{model_key}"
        return spec.name

    def generate(
        self,
        prompt: str,
        model_key: str = "small",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> GenerationResult:
        """Return a deterministic canned completion with realistic token and latency metrics."""
        model_name = self._resolve_model_name(model_key)
        if prompt in self._canned_responses:
            raw_text = self._canned_responses[prompt]
        elif self._response_fn is not None:
            raw_text = self._response_fn(prompt, model_key, temperature, max_tokens)
        else:
            raw_text = _default_canned_text(prompt, model_key, temperature)

        words = raw_text.split()
        if max_tokens > 0 and len(words) > max_tokens:
            raw_text = " ".join(words[:max_tokens])

        tokens_in = _estimate_tokens(prompt)
        tokens_out = min(max_tokens, _estimate_tokens(raw_text)) if max_tokens > 0 else 0
        base_ms = _TIER_BASE_LATENCY_MS.get(model_key, 350.0)
        latency_ms = round(base_ms + _deterministic_jitter(f"{model_key}:{prompt}", 90.0), 3)

        return GenerationResult(
            text=raw_text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            provider=self.provider,
            model=model_name,
            model_key=model_key,
            cached=False,
            retry_ms=0.0,
            retries=0,
        )
