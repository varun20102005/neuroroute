"""SQLite-backed disk call cache keyed by (provider, model, prompt, temperature)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from neuroroute.clients.base import GenerationResult, LLMClient
from neuroroute.config import AppConfig

_CREATE_CALL_CACHE_SQL = """
CREATE TABLE IF NOT EXISTS call_cache (
    cache_key TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    model_key TEXT NOT NULL,
    temperature REAL NOT NULL,
    response_text TEXT NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);
"""


def make_cache_key(
    provider: str,
    model: str,
    prompt: str,
    temperature: float,
) -> str:
    """Build a deterministic SHA-256 key from provider, model, prompt, and temperature."""
    canonical = json.dumps(
        [provider, model, prompt, round(float(temperature), 6)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class DiskCallCache:
    """Persistent SQLite cache for LLM completions."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute(_CREATE_CALL_CACHE_SQL)
            self._conn.commit()

    def get(
        self,
        provider: str,
        model: str,
        prompt: str,
        temperature: float,
        *,
        model_key: str = "",
    ) -> GenerationResult | None:
        """Fetch a cached completion, or return None on cache miss."""
        key = make_cache_key(provider, model, prompt, temperature)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT provider, model, model_key, response_text, tokens_in, tokens_out, latency_ms
                FROM call_cache
                WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()
        if row is None:
            return None
        return GenerationResult(
            text=str(row["response_text"]),
            tokens_in=int(row["tokens_in"]),
            tokens_out=int(row["tokens_out"]),
            latency_ms=float(row["latency_ms"]),
            provider=str(row["provider"]),
            model=str(row["model"]),
            model_key=model_key or str(row["model_key"]),
            cached=True,
            retry_ms=0.0,
            retries=0,
        )

    def set(
        self,
        result: GenerationResult,
        prompt: str,
        temperature: float,
    ) -> str:
        """Store a successful completion in the SQLite call cache."""
        key = make_cache_key(result.provider, result.model, prompt, temperature)
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO call_cache (
                    cache_key, provider, model, model_key, temperature,
                    response_text, tokens_in, tokens_out, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    result.provider,
                    result.model,
                    result.model_key,
                    round(float(temperature), 6),
                    result.text,
                    result.tokens_in,
                    result.tokens_out,
                    result.latency_ms,
                    created_at,
                ),
            )
            self._conn.commit()
        return key

    def count(self) -> int:
        """Return total number of cached entries."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM call_cache").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def clear(self) -> None:
        """Remove all entries from the call cache."""
        with self._lock:
            self._conn.execute("DELETE FROM call_cache")
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()


class CachedLLMClient:
    """LLMClient wrapper that serves repeated calls from DiskCallCache."""

    def __init__(
        self,
        client: LLMClient,
        cache: DiskCallCache,
        config: AppConfig,
    ) -> None:
        self._client = client
        self._cache = cache
        self._config = config

    def _resolve_provider_and_model(self, model_key: str) -> tuple[str, str]:
        spec = self._config.models.get(model_key)
        if spec is None:
            provider = "mock" if self._config.client.use_mock else "unknown"
            return provider, f"mock-{model_key}" if self._config.client.use_mock else model_key
        provider = "mock" if self._config.client.use_mock else spec.provider
        return provider, spec.name

    def generate(
        self,
        prompt: str,
        model_key: str = "small",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> GenerationResult:
        """Return cached response on hit, otherwise call client and populate cache."""
        provider, model_name = self._resolve_provider_and_model(model_key)
        cached = self._cache.get(
            provider,
            model_name,
            prompt,
            temperature,
            model_key=model_key,
        )
        if cached is not None:
            return cached

        result = self._client.generate(
            prompt=prompt,
            model_key=model_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._cache.set(result, prompt, temperature)
        return result
