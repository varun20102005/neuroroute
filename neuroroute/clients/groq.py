"""Groq API client wrapper using the OpenAI-compatible chat completions endpoint."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping

from neuroroute.clients.base import ClientError, GenerationResult, retry_with_backoff
from neuroroute.config import AppConfig, get_api_key

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}

HttpTransport = Callable[
    [str, Mapping[str, str], dict[str, Any], float],
    tuple[int, dict[str, Any]],
]


def _default_http_post(
    url: str,
    headers: Mapping[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
) -> tuple[int, dict[str, Any]]:
    """Send a JSON POST request using Python's standard library."""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8")
            parsed = json.loads(raw) if raw else {}
            return int(response.status), parsed
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", errors="replace")
        try:
            parsed_err = json.loads(raw_err) if raw_err else {}
        except json.JSONDecodeError:
            parsed_err = {"error": {"message": raw_err}}
        return int(exc.code), parsed_err
    except TimeoutError as exc:
        raise TimeoutError(f"Groq request timed out after {timeout_seconds}s") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise TimeoutError(f"Groq request timed out after {timeout_seconds}s") from exc
        raise OSError(f"Groq network error: {exc.reason}") from exc


def _extract_choice_text(data: Mapping[str, Any]) -> str:
    """Extract assistant message text from an OpenAI-compatible response payload."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ClientError("Groq response contained no choices.", retryable=False)
    message = choices[0].get("message", {})
    content = message.get("content")
    if content is None:
        raise ClientError("Groq response choice contained no message content.", retryable=False)
    return str(content)


def _extract_usage(data: Mapping[str, Any]) -> tuple[int, int]:
    """Extract (tokens_in, tokens_out) from Groq usage metadata."""
    usage = data.get("usage")
    if not isinstance(usage, Mapping):
        return 0, 0
    return int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


class GroqClient:
    """Groq LLM client implementing the common LLMClient interface."""

    provider = "groq"

    def __init__(
        self,
        config: AppConfig,
        *,
        api_key: str | None = None,
        endpoint_url: str = GROQ_CHAT_COMPLETIONS_URL,
        transport: HttpTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._config = config
        self._api_key = api_key if api_key is not None else get_api_key("groq")
        self._endpoint_url = endpoint_url
        self._transport = transport or _default_http_post
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn

    def _resolve_model_name(self, model_key: str) -> str:
        spec = self._config.models.get(model_key)
        if spec is None:
            raise ValueError(f"Unknown model_key: {model_key!r}")
        if spec.provider != self.provider:
            raise ValueError(
                f"Model key {model_key!r} uses provider {spec.provider!r}, expected {self.provider!r}."
            )
        return spec.name

    def _single_attempt(
        self,
        *,
        model_name: str,
        prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[dict[str, Any], float]:
        if not self._api_key:
            raise ClientError("GROQ_API_KEY is not configured.", retryable=False)

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "NeuroRoute/0.1",
        }
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        start = self._clock_fn()
        status, data = self._transport(
            self._endpoint_url,
            headers,
            payload,
            self._config.client.timeout_seconds,
        )
        elapsed_ms = (self._clock_fn() - start) * 1000.0

        if status == 200:
            return data, elapsed_ms

        error_msg = str(data.get("error", {}).get("message", f"HTTP {status}"))
        raise ClientError(
            f"Groq API error ({status}): {error_msg}",
            status_code=status,
            retryable=status in _RETRYABLE_STATUS_CODES,
        )

    def generate(
        self,
        prompt: str,
        model_key: str = "small",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> GenerationResult:
        """Generate a completion from Groq with retry, backoff, and timeout."""
        model_name = self._resolve_model_name(model_key)
        data, latency_ms, retry_ms, retries = retry_with_backoff(
            lambda: self._single_attempt(
                model_name=model_name,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            ),
            max_retries=self._config.client.max_retries,
            backoff_base_seconds=self._config.client.backoff_base_seconds,
            sleep_fn=self._sleep_fn,
        )
        text = _extract_choice_text(data)
        tokens_in, tokens_out = _extract_usage(data)
        return GenerationResult(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=round(latency_ms, 3),
            provider=self.provider,
            model=model_name,
            model_key=model_key,
            cached=False,
            retry_ms=round(retry_ms, 3),
            retries=retries,
        )
