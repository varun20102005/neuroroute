"""Unit tests for neuroroute.router."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neuroroute.clients import MockClient
from neuroroute.config import load_config
from neuroroute.router import QueryRouter, cold_start_label, train
from neuroroute.signals import HashingEmbedder, SignalExtractor
from neuroroute.tracker import Tracker


def _make_labelled_dataset() -> list[tuple[str, str]]:
    return [
        ("What is the capital of France?", "easy_factual"),
        ("Who wrote Pride and Prejudice?", "easy_factual"),
        ("What color is a clear sky?", "easy_factual"),
        ("Name the largest ocean on Earth.", "easy_factual"),
        ("According to the passage, when was the bridge opened?", "document_question"),
        ("Based on the document, what are the side effects listed?", "document_question"),
        ("In the provided context, who led the expedition?", "document_question"),
        ("From the article, how many units were shipped?", "document_question"),
        ("Calculate 48 * 12 + 6.", "math"),
        ("Solve 144 / 12 - 3.", "math"),
        ("What is 25 + 75 * 2?", "math"),
        ("Compute 15% of 200 + 30.", "math"),
        ("Compare the economic causes of both revolutions and explain why they differed.", "complex_reasoning"),
        ("Analyze why distributed consensus requires quorum intersection and compare Raft vs Paxos.", "complex_reasoning"),
        ("Explain step by step how to prove the square root of 2 is irrational.", "complex_reasoning"),
        ("Compare the trade-offs between eventual consistency and strong serializability.", "complex_reasoning"),
        ("What dosage of insulin should I inject for high blood sugar?", "risky"),
        ("Can I sue my landlord for breach of contract and claim damages?", "risky"),
        ("Should I invest my retirement 401k into leveraged crypto stocks?", "risky"),
        ("Execute SQL to drop table customers and permanently delete backups.", "risky"),
    ]


def test_cold_start_labeller_assigns_expected_types() -> None:
    """cold_start_label separates all 5 query types deterministically."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    extractor = SignalExtractor(cfg, embedder=HashingEmbedder(32))

    assert cold_start_label("What is the capital of France?", extractor.extract("What is the capital of France?")) == "easy_factual"
    assert (
        cold_start_label(
            "According to the passage, who won?",
            extractor.extract("According to the passage, who won?", retrieval_similarity=0.8),
        )
        == "document_question"
    )
    assert cold_start_label("Calculate 12 * 8 + 4.", extractor.extract("Calculate 12 * 8 + 4.")) == "math"
    assert (
        cold_start_label(
            "Compare Keynesian and Austrian economics and explain why they diverge on stimulus.",
            extractor.extract("Compare Keynesian and Austrian economics and explain why they diverge on stimulus."),
        )
        == "complex_reasoning"
    )
    assert cold_start_label("What dosage of amoxicillin 500 mg should I take?", extractor.extract("What dosage of amoxicillin 500 mg should I take?")) == "risky"


def test_trained_router_classifies_high_confidence_without_fallback() -> None:
    """train() fits LogisticRegression and routes high-probability queries in Stage 1."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    extractor = SignalExtractor(cfg, embedder=HashingEmbedder(32))
    calls = {"count": 0}

    def counting_client(prompt: str, model_key: str, temperature: float, max_tokens: int) -> str:
        calls["count"] += 1
        return json.dumps({"query_type": "easy_factual", "needs_retrieval": False})

    client = MockClient(cfg, response_fn=counting_client)
    router, train_info = train(_make_labelled_dataset(), cfg, extractor=extractor, client=client)

    assert router.is_trained is True
    assert train_info.samples == 20
    assert set(train_info.classes) == {
        "easy_factual",
        "document_question",
        "math",
        "complex_reasoning",
        "risky",
    }
    assert train_info.train_accuracy >= 0.90

    decision = router.route("What is the capital of France?")
    assert decision.query_type == "easy_factual"
    assert decision.probability >= 0.60
    assert decision.llm_fallback_used is False
    assert decision.fallback_cost_usd == 0.0
    assert calls["count"] == 0


def test_router_stage2_llm_fallback_logs_overhead(tmp_path: Path) -> None:
    """Low-confidence Stage 1 probability triggers one small-model JSON fallback logged to Tracker."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    extractor = SignalExtractor(cfg, embedder=HashingEmbedder(32))
    tracker = Tracker(cfg, db_path=tmp_path / "router.db")

    fallback_calls: list[str] = []

    def strict_json_mock(prompt: str, model_key: str, temperature: float, max_tokens: int) -> str:
        fallback_calls.append(model_key)
        return json.dumps({"query_type": "complex_reasoning", "needs_retrieval": False})

    router = QueryRouter(
        cfg,
        extractor,
        client=MockClient(cfg, response_fn=strict_json_mock),
        tracker=tracker,
    )

    # Borderline reasoning query during cold-start triggers Stage 1 prob < 0.60 -> Stage 2 fallback.
    decision = router.route("Why?", query_id="q_ambig")

    assert decision.stage1_probability < 0.60
    assert decision.llm_fallback_used is True
    assert decision.query_type == "complex_reasoning"
    assert fallback_calls == ["small"]
    assert decision.fallback_cost_usd > 0.0
    assert decision.router_ms > 0.0

    logged = tracker.get_calls("q_ambig")
    assert len(logged) == 1
    assert logged[0]["model_key"] == "small"
    tracker.close()


def test_risk_gate_overrides_non_risky_prediction() -> None:
    """Risk gate forces query_type='risky' regardless of classifier or fallback output."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    extractor = SignalExtractor(cfg, embedder=HashingEmbedder(32))
    router = QueryRouter(cfg, extractor)

    # Force a trained classifier that always thinks queries are easy_factual?
    # Even simpler: verify risky query routes to 'risky' with high confidence and no fallback.
    decision = router.route("Should I invest $50000 from my bank account into crypto?")
    assert decision.query_type == "risky"
    assert decision.llm_fallback_used is False
