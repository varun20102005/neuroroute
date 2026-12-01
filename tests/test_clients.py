"""Unit tests for neuroroute.clients (Groq wrapper, MockClient, retry, and factory)."""

from __future__ import annotations

from typing import Any, Mapping

import pytest

from neuroroute.clients import (
    ClientError,
    GenerationResult,
    GroqClient,
    MockClient,
    ProviderRouterClient,
    create_client,
)
from neuroroute.config import load_config


def test_create_client_selects_mock_when_enabled() -> None:
    """USE_MOCK=true causes create_client to return a deterministic MockClient."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    client = create_client(cfg)

    assert isinstance(client, MockClient)
    r1 = client.generate("What is the capital of France?", model_key="small", temperature=0.0)
    r2 = client.generate("What is the capital of France?", model_key="small", temperature=0.0)

    assert r1 == r2
    assert r1.text == "Paris"
    assert r1.tokens_in > 0
    assert r1.tokens_out > 0
    assert r1.latency_ms > 0
    assert r1.provider == "mock"


def test_groq_client_success_and_retry_with_backoff() -> None:
    """GroqClient retries 429/TimeoutError with exponential backoff and excludes retry sleep from latency_ms."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "false"}, env_file=None)
    attempts = {"count": 0}
    sleeps: list[float] = []
    # Attempt 1: start & end (2 ticks); Attempt 2: start then raises (1 tick); Attempt 3: start & end (2 ticks)
    clock_ticks = iter([10.0, 10.05, 11.0, 12.0, 12.25])

    def fake_transport(
        url: str,
        headers: Mapping[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> tuple[int, dict[str, Any]]:
        attempts["count"] += 1
        assert "Bearer gsk_test" == headers["Authorization"]
        assert timeout == pytest.approx(30.0)
        assert payload["model"] == cfg.models["small"].name
        if attempts["count"] == 1:
            return 429, {"error": {"message": "rate limited"}}
        if attempts["count"] == 2:
            raise TimeoutError("timed out")
        return 200, {
            "choices": [{"message": {"content": "42"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        }

    client = GroqClient(
        cfg,
        api_key="gsk_test",
        transport=fake_transport,
        sleep_fn=sleeps.append,
        clock_fn=lambda: next(clock_ticks),
    )
    res = client.generate("6 * 7 = ?", model_key="small", temperature=0.0, max_tokens=64)

    assert res.text == "42"
    assert res.tokens_in == 12
    assert res.tokens_out == 3
    assert res.latency_ms == pytest.approx(250.0)
    assert res.retries == 2
    assert res.retry_ms == pytest.approx(1500.0)  # 0.5s + 1.0s
    assert sleeps == [0.5, 1.0]
    assert res.provider == "groq"


def test_groq_client_non_retryable_error_fails_fast() -> None:
    """HTTP 401 raises ClientError immediately without retrying."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "false"}, env_file=None)
    sleeps: list[float] = []
    calls = {"n": 0}

    def fake_transport(
        url: str,
        headers: Mapping[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> tuple[int, dict[str, Any]]:
        calls["n"] += 1
        return 401, {"error": {"message": "invalid api key"}}

    client = GroqClient(cfg, api_key="bad", transport=fake_transport, sleep_fn=sleeps.append)
    with pytest.raises(ClientError, match="401"):
        client.generate("hello", model_key="small")

    assert calls["n"] == 1
    assert sleeps == []


def test_groq_client_missing_api_key_raises() -> None:
    """Missing API key raises non-retryable ClientError."""
    cfg = load_config(config_path="config.yaml", env={}, env_file=None)
    client = GroqClient(cfg, api_key="")
    with pytest.raises(ClientError, match="GROQ_API_KEY"):
        client.generate("hello", model_key="small")


def test_provider_router_supports_second_provider() -> None:
    """ProviderRouterClient dispatches to registered providers without changing callers."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "false"}, env_file=None)

    class StubSecondProvider:
        def generate(
            self,
            prompt: str,
            model_key: str = "small",
            temperature: float = 0.0,
            max_tokens: int = 512,
        ) -> GenerationResult:
            return GenerationResult(
                text="gemini-ok",
                tokens_in=5,
                tokens_out=2,
                latency_ms=110.0,
                provider="gemini",
                model=cfg.models[model_key].name,
                model_key=model_key,
            )

    router_client = ProviderRouterClient(
        cfg,
        providers={"groq": MockClient(cfg), "gemini": StubSecondProvider()},
    )
    large_res = router_client.generate("Explain gravity", model_key="large")
    small_res = router_client.generate("What is the capital of France?", model_key="small")

    assert large_res.provider == "gemini"
    assert large_res.text == "gemini-ok"
    assert small_res.text == "Paris"
