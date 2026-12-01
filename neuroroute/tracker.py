"""Cost computation and SQLite metering/trace logger for NeuroRoute."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from neuroroute.clients.base import GenerationResult
from neuroroute.config import AppConfig, ModelPrice

_CREATE_CALLS_SQL = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id TEXT,
    timestamp TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_key TEXT NOT NULL,
    model TEXT NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    retry_ms REAL NOT NULL,
    retries INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    actual_cost_usd REAL NOT NULL,
    cached INTEGER NOT NULL,
    status TEXT NOT NULL,
    error TEXT
);
"""

_CREATE_QUERIES_SQL = """
CREATE TABLE IF NOT EXISTS queries (
    query_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    query_text TEXT NOT NULL,
    query_type TEXT NOT NULL,
    chosen_graph TEXT NOT NULL,
    route TEXT NOT NULL,
    confidence REAL NOT NULL,
    escalations INTEGER NOT NULL,
    total_cost_usd REAL NOT NULL,
    total_ms REAL NOT NULL,
    router_ms REAL NOT NULL,
    outcome TEXT NOT NULL,
    is_correct INTEGER,
    trace_json TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class CallRecord:
    """Metered record of a single LLM provider call."""

    call_id: int
    query_id: str | None
    timestamp: str
    provider: str
    model_key: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    retry_ms: float
    retries: int
    cost_usd: float
    actual_cost_usd: float
    cached: bool
    status: str
    error: str | None = None


def compute_cost(tokens_in: int, tokens_out: int, price: ModelPrice | None) -> float:
    """Compute USD cost from token counts and per-1M-token pricing."""
    if tokens_in < 0 or tokens_out < 0:
        raise ValueError("Token counts must be non-negative.")
    if price is None:
        return 0.0
    input_cost = (tokens_in / 1_000_000.0) * price.input_per_1m_usd
    output_cost = (tokens_out / 1_000_000.0) * price.output_per_1m_usd
    return round(input_cost + output_cost, 10)


def build_trace(
    *,
    query_id: str,
    signals: Mapping[str, Any],
    router: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]],
    final: Mapping[str, Any],
    query_type: str | None = None,
    chosen_graph: str | None = None,
    rejected_graphs: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble a trace dictionary conforming to TRD section 5."""
    trace: dict[str, Any] = {
        "query_id": query_id,
        "signals": dict(signals),
        "router": dict(router),
        "steps": [dict(step) for step in steps],
        "final": dict(final),
    }
    if query_type is not None:
        trace["query_type"] = query_type
    if chosen_graph is not None:
        trace["chosen_graph"] = chosen_graph
    if rejected_graphs is not None:
        trace["rejected_graphs"] = [dict(item) for item in rejected_graphs]
    return trace


def _validate_trace(trace: Mapping[str, Any]) -> None:
    """Ensure required top-level trace keys exist per TRD section 5."""
    required = ("query_id", "signals", "router", "steps", "final")
    missing = [key for key in required if key not in trace]
    if missing:
        raise ValueError(f"Trace missing required keys: {missing}")


class Tracker:
    """SQLite metering and trace logger for calls and end-to-end queries."""

    def __init__(self, config: AppConfig, db_path: Path | str | None = None) -> None:
        self._config = config
        self._db_path = Path(db_path) if db_path is not None else config.cache.db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute(_CREATE_CALLS_SQL)
            self._conn.execute(_CREATE_QUERIES_SQL)
            self._conn.commit()

    def estimate_cost(self, model_name: str, tokens_in: int, tokens_out: int) -> float:
        """Compute USD cost using the price table in AppConfig."""
        return compute_cost(tokens_in, tokens_out, self._config.get_price(model_name))

    def log_call(
        self,
        result: GenerationResult,
        *,
        query_id: str | None = None,
        status: str = "ok",
        error: str | None = None,
    ) -> CallRecord:
        """Compute call cost and persist the call record to SQLite."""
        cost_usd = self.estimate_cost(result.model, result.tokens_in, result.tokens_out)
        actual_cost_usd = 0.0 if result.cached else cost_usd
        timestamp = datetime.now(timezone.utc).isoformat()

        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO calls (
                    query_id, timestamp, provider, model_key, model,
                    tokens_in, tokens_out, latency_ms, retry_ms, retries,
                    cost_usd, actual_cost_usd, cached, status, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_id,
                    timestamp,
                    result.provider,
                    result.model_key,
                    result.model,
                    result.tokens_in,
                    result.tokens_out,
                    result.latency_ms,
                    result.retry_ms,
                    result.retries,
                    cost_usd,
                    actual_cost_usd,
                    int(result.cached),
                    status,
                    error,
                ),
            )
            self._conn.commit()
            call_id = int(cursor.lastrowid)

        return CallRecord(
            call_id=call_id,
            query_id=query_id,
            timestamp=timestamp,
            provider=result.provider,
            model_key=result.model_key,
            model=result.model,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            latency_ms=result.latency_ms,
            retry_ms=result.retry_ms,
            retries=result.retries,
            cost_usd=cost_usd,
            actual_cost_usd=actual_cost_usd,
            cached=result.cached,
            status=status,
            error=error,
        )

    def log_error_call(
        self,
        *,
        provider: str,
        model_key: str,
        model: str,
        error: str,
        query_id: str | None = None,
        latency_ms: float = 0.0,
        retry_ms: float = 0.0,
        retries: int = 0,
    ) -> CallRecord:
        """Persist a failed provider call with zero token cost."""
        failed = GenerationResult(
            text="",
            tokens_in=0,
            tokens_out=0,
            latency_ms=latency_ms,
            provider=provider,
            model=model,
            model_key=model_key,
            cached=False,
            retry_ms=retry_ms,
            retries=retries,
        )
        return self.log_call(failed, query_id=query_id, status="error", error=error)

    def log_query(
        self,
        trace: Mapping[str, Any],
        *,
        query_text: str = "",
        outcome: str = "completed",
        is_correct: bool | None = None,
    ) -> dict[str, Any]:
        """Persist a full query trace (TRD section 5) to SQLite."""
        _validate_trace(trace)
        timestamp = datetime.now(timezone.utc).isoformat()
        query_id = str(trace["query_id"])
        router_info = trace["router"]
        final_info = trace["final"]
        query_type = str(trace.get("query_type") or router_info.get("tier") or "unknown")
        chosen_graph = str(trace.get("chosen_graph") or router_info.get("tier") or "unknown")
        route = str(router_info.get("tier") or chosen_graph)
        confidence = float(final_info.get("confidence", 0.0))
        escalations = int(final_info.get("escalations", 0))
        total_cost = float(final_info.get("total_cost", 0.0))
        total_ms = float(final_info.get("total_ms", 0.0))
        router_ms = float(router_info.get("router_ms", 0.0))
        trace_json = json.dumps(dict(trace), ensure_ascii=False)
        correct_int = None if is_correct is None else int(is_correct)

        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO queries (
                    query_id, timestamp, query_text, query_type, chosen_graph,
                    route, confidence, escalations, total_cost_usd, total_ms,
                    router_ms, outcome, is_correct, trace_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_id,
                    timestamp,
                    query_text,
                    query_type,
                    chosen_graph,
                    route,
                    confidence,
                    escalations,
                    total_cost,
                    total_ms,
                    router_ms,
                    outcome,
                    correct_int,
                    trace_json,
                ),
            )
            self._conn.commit()
        return dict(trace)

    def get_calls(self, query_id: str | None = None) -> list[dict[str, Any]]:
        """Return logged calls, optionally filtered by query_id."""
        with self._lock:
            if query_id is None:
                rows = self._conn.execute("SELECT * FROM calls ORDER BY id ASC").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM calls WHERE query_id = ? ORDER BY id ASC",
                    (query_id,),
                ).fetchall()
        return [dict(row) for row in rows]

    def get_query_trace(self, query_id: str) -> dict[str, Any] | None:
        """Return the parsed JSON trace for a logged query_id."""
        with self._lock:
            row = self._conn.execute(
                "SELECT trace_json FROM queries WHERE query_id = ?",
                (query_id,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(str(row["trace_json"]))

    def list_queries(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent query summary rows."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT query_id, timestamp, query_text, query_type, chosen_graph,
                       route, confidence, escalations, total_cost_usd, total_ms,
                       router_ms, outcome, is_correct
                FROM queries
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_model_stats(self) -> dict[str, dict[str, float]]:
        """Aggregate average latency and cost per model_key from successful calls."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT model_key,
                       COUNT(*) AS call_count,
                       AVG(latency_ms) AS avg_latency_ms,
                       AVG(cost_usd) AS avg_cost_usd
                FROM calls
                WHERE status = 'ok'
                GROUP BY model_key
                """
            ).fetchall()
        return {
            str(row["model_key"]): {
                "call_count": float(row["call_count"]),
                "avg_latency_ms": float(row["avg_latency_ms"] or 0.0),
                "avg_cost_usd": float(row["avg_cost_usd"] or 0.0),
            }
            for row in rows
        }

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
