"""Unit tests for neuroroute.cache."""

from __future__ import annotations

from pathlib import Path

from neuroroute.cache import CachedLLMClient, DiskCallCache, make_cache_key
from neuroroute.clients import GenerationResult, MockClient
from neuroroute.config import load_config


def test_make_cache_key_sensitivity() -> None:
    """Cache key changes whenever provider, model, prompt, or temperature changes."""
    base = make_cache_key("groq", "llama-3.1-8b-instant", "hello", 0.0)
    assert base == make_cache_key("groq", "llama-3.1-8b-instant", "hello", 0.0)
    assert base != make_cache_key("gemini", "llama-3.1-8b-instant", "hello", 0.0)
    assert base != make_cache_key("groq", "llama-3.3-70b-versatile", "hello", 0.0)
    assert base != make_cache_key("groq", "llama-3.1-8b-instant", "hello!", 0.0)
    assert base != make_cache_key("groq", "llama-3.1-8b-instant", "hello", 0.3)


def test_disk_call_cache_persists_across_instances(tmp_path: Path) -> None:
    """Entries written to DiskCallCache survive reopening the SQLite file."""
    db_file = tmp_path / "cache.db"
    cache1 = DiskCallCache(db_file)
    sample = GenerationResult(
        text="Paris",
        tokens_in=10,
        tokens_out=1,
        latency_ms=150.0,
        provider="groq",
        model="llama-3.1-8b-instant",
        model_key="small",
    )
    cache1.set(sample, "Capital of France?", 0.0)
    assert cache1.count() == 1
    cache1.close()

    cache2 = DiskCallCache(db_file)
    hit = cache2.get("groq", "llama-3.1-8b-instant", "Capital of France?", 0.0)
    miss = cache2.get("groq", "llama-3.1-8b-instant", "Capital of France?", 0.5)
    assert hit is not None
    assert hit.text == "Paris"
    assert hit.cached is True
    assert miss is None
    cache2.close()


def test_cached_llm_client_avoids_duplicate_calls(tmp_path: Path) -> None:
    """CachedLLMClient serves identical prompt+temperature from disk cache."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    calls = {"count": 0}

    def counting_response(prompt: str, model_key: str, temperature: float, max_tokens: int) -> str:
        calls["count"] += 1
        return f"answer-{calls['count']}"

    mock_client = MockClient(cfg, response_fn=counting_response)
    cache = DiskCallCache(tmp_path / "calls.db")
    cached_client = CachedLLMClient(mock_client, cache, cfg)

    first = cached_client.generate("Who wrote Hamlet?", model_key="small", temperature=0.0)
    second = cached_client.generate("Who wrote Hamlet?", model_key="small", temperature=0.0)
    third = cached_client.generate("Who wrote Hamlet?", model_key="small", temperature=0.4)

    assert calls["count"] == 2
    assert first.cached is False
    assert second.cached is True
    assert second.text == first.text
    assert third.cached is False
    assert third.text != first.text
    cache.close()
