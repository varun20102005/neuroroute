"""Unit tests for neuroroute.tracker."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuroroute.cache import CachedLLMClient, DiskCallCache
from neuroroute.clients import GenerationResult, MockClient
from neuroroute.config import ModelPrice, load_config
from neuroroute.tracker import Tracker, build_trace, compute_cost


def test_compute_cost_calculation_and_validation() -> None:
    """compute_cost calculates USD cost accurately per 1M tokens."""
    price = ModelPrice(input_per_1m_usd=0.50, output_per_1m_usd=1.50, is_placeholder=False)
    cost = compute_cost(tokens_in=2000, tokens_out=1000, price=price)
    # 2000 * 0.50 / 1e6 + 1000 * 1.50 / 1e6 = 0.001 + 0.0015 = 0.0025
    assert cost == pytest.approx(0.0025)
    assert compute_cost(100, 100, None) == 0.0

    with pytest.raises(ValueError, match="non-negative"):
        compute_cost(-1, 10, price)


def test_tracker_logs_calls_and_queries_to_sqlite(tmp_path: Path) -> None:
    """Tracker persists individual calls and TRD section 5 query traces."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    db_path = tmp_path / "tracker.db"
    tracker = Tracker(cfg, db_path=db_path)

    small_model = cfg.models["small"].name
    res1 = GenerationResult(
        text="Paris",
        tokens_in=1000,
        tokens_out=500,
        latency_ms=210.0,
        provider="mock",
        model=small_model,
        model_key="small",
        cached=False,
    )
    rec1 = tracker.log_call(res1, query_id="q_0001")
    expected_cost = (1000 / 1_000_000.0) * 0.05 + (500 / 1_000_000.0) * 0.08
    assert rec1.cost_usd == pytest.approx(expected_cost)
    assert rec1.actual_cost_usd == pytest.approx(expected_cost)

    trace = build_trace(
        query_id="q_0001",
        signals={"difficulty": 0.15, "needs_retrieval": False, "risk": 0.02},
        router={"tier": "simple_factual", "prob": 0.91, "llm_fallback_used": False, "router_ms": 4.2},
        steps=[
            {
                "name": "generate",
                "model": "small",
                "tokens_in": 1000,
                "tokens_out": 500,
                "ms": 210.0,
                "cost": rec1.cost_usd,
            }
        ],
        final={"confidence": 0.94, "total_cost": rec1.cost_usd, "total_ms": 214.2, "escalations": 0},
        query_type="simple_factual",
        chosen_graph="simple_factual_v1",
        rejected_graphs=[{"graph": "complex_reasoning_v1", "reason": "unnecessary cost"}],
    )
    tracker.log_query(trace, query_text="What is the capital of France?", is_correct=True)

    loaded_trace = tracker.get_query_trace("q_0001")
    assert loaded_trace is not None
    assert loaded_trace["query_id"] == "q_0001"
    assert loaded_trace["chosen_graph"] == "simple_factual_v1"
    assert loaded_trace["final"]["escalations"] == 0

    calls = tracker.get_calls("q_0001")
    assert len(calls) == 1
    assert calls[0]["model"] == small_model

    stats = tracker.get_model_stats()
    assert stats["small"]["call_count"] == 1.0
    assert stats["small"]["avg_latency_ms"] == pytest.approx(210.0)
    tracker.close()


def test_cached_client_plus_tracker_records_zero_actual_cost_on_hit(tmp_path: Path) -> None:
    """Cache hits record actual_cost_usd=0 while preserving modeled cost_usd."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    db_path = tmp_path / "neuroroute.db"
    cache = DiskCallCache(db_path)
    tracker = Tracker(cfg, db_path=db_path)
    client = CachedLLMClient(MockClient(cfg), cache, cfg)

    r1 = client.generate("2 + 2 = ?", model_key="small", temperature=0.0)
    r2 = client.generate("2 + 2 = ?", model_key="small", temperature=0.0)

    c1 = tracker.log_call(r1, query_id="q_1")
    c2 = tracker.log_call(r2, query_id="q_2")

    assert c1.cached is False
    assert c1.actual_cost_usd == pytest.approx(c1.cost_usd)
    assert c2.cached is True
    assert c2.cost_usd == pytest.approx(c1.cost_usd)
    assert c2.actual_cost_usd == 0.0

    cache.close()
    tracker.close()
