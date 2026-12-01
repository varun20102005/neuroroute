"""Provider-agnostic LLM client interface, result schema, and retry helper."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Protocol, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class GenerationResult:
    """Standardized output returned by every LLM provider wrapper."""

    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    provider: str
    model: str
    model_key: str
    cached: bool = False
    retry_ms: float = 0.0
    retries: int = 0


class ClientError(RuntimeError):
    """Raised when a provider request fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class LLMClient(Protocol):
    """Provider-agnostic text generation interface."""

    def generate(
        self,
        prompt: str,
        model_key: str = "small",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> GenerationResult:
        """Generate a completion for the given logical model key."""
        ...


def retry_with_backoff(
    operation: Callable[[], tuple[T, float]],
    *,
    max_retries: int = 3,
    backoff_base_seconds: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[T, float, float, int]:
    """Execute an operation with exponential backoff on retryable errors.

    Returns (result, attempt_latency_ms, retry_overhead_ms, retry_count).
    Backoff sleep and failed-attempt time are tracked separately in retry_overhead_ms.
    """
    retry_ms = 0.0
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            result, attempt_ms = operation()
            return result, attempt_ms, retry_ms, attempt
        except ClientError as exc:
            last_error = exc
            if not exc.retryable or attempt >= max_retries:
                raise
        except (TimeoutError, OSError) as exc:
            last_error = ClientError(str(exc), retryable=True)
            if attempt >= max_retries:
                raise last_error from exc

        delay_s = backoff_base_seconds * (2**attempt)
        retry_ms += delay_s * 1000.0
        if delay_s > 0:
            sleep_fn(delay_s)

    assert last_error is not None
    raise last_error
