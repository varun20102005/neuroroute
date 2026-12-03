"""Unit tests for neuroroute.pipeline (end-to-end execution, escalation, budget, failures)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neuroroute.clients import ClientError, GenerationResult, MockClient
from neuroroute.config import BudgetConfig, load_config
from neuroroute.pipeline import NeuroRoutePipeline
from neuroroute.retrieval import Retriever
from neuroroute.signals import HashingEmbedder
from neuroroute.tracker import Tracker


def _load_mock_config():
    return load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)


def test_pipeline_normal_execution_and_sqlite_trace(tmp_path: Path) -> None:
    """Pipeline executes signal extraction -> routing -> planning -> execution -> tracking cleanly."""
    cfg = _load_mock_config()
    tracker = Tracker(cfg, db_path=tmp_path / "normal.db")
    embedder = HashingEmbedder(dimension=64)
    retriever = Retriever(embedder=embedder)
    retriever.add_passages(
        [{"doc_id": "dna", "context": "CRISPR uses the Cas9 enzyme to edit DNA sequences."}]
    )

    def response_fn(prompt: str, model_key: str, temperature: float, max_tokens: int) -> str:
        if model_key == "verifier":
            return json.dumps({"verdict": "supported", "score": 0.94, "reason": "Matches evidence."})
        if "capital of france" in prompt.lower():
            return "Paris"
        if "crispr" in prompt.lower():
            return "CRISPR uses the Cas9 enzyme."
        return "42"

    client = MockClient(cfg, response_fn=response_fn)
    pipeline = NeuroRoutePipeline(
        cfg,
        client,
        retriever=retriever,
        tracker=tracker,
        embedder=embedder,
    )

    factual_res = pipeline.run("What is the capital of France?", query_id="q_norm_factual")
    assert factual_res.query_type == "easy_factual"
    assert factual_res.chosen_graph == "simple_factual_fast"
    assert factual_res.answer == "Paris"
    assert factual_res.escalations == 0
    assert factual_res.low_confidence is False
    assert factual_res.failed is False
    assert len(factual_res.attempts) == 1

    rag_res = pipeline.run(
        "According to the passage, what enzyme does CRISPR use?",
        query_id="q_norm_rag",
    )
    assert rag_res.query_type == "document_question"
    assert rag_res.chosen_graph == "document_rag_mid"
    assert rag_res.escalations == 0
    assert rag_res.low_confidence is False

    stored_trace = tracker.get_query_trace("q_norm_factual")
    assert stored_trace is not None
    assert stored_trace["chosen_graph"] == "simple_factual_fast"
    assert stored_trace["final"]["escalations"] == 0
    assert len(tracker.get_calls("q_norm_factual")) >= 2
    tracker.close()


def test_pipeline_escalates_on_low_confidence_and_succeeds_at_stronger_tier(tmp_path: Path) -> None:
    """Disagreement at tier 0 escalates to tier 1/tier 2 where verified answer is accepted."""
    cfg = _load_mock_config()
    tracker = Tracker(cfg, db_path=tmp_path / "escalate.db")
    embedder = HashingEmbedder(dimension=64)

    def escalating_fn(prompt: str, model_key: str, temperature: float, max_tokens: int) -> str:
        if model_key == "verifier":
            if "Berlin" in prompt:
                return json.dumps({"verdict": "supported", "score": 0.95, "reason": "Verified Berlin."})
            return json.dumps({"verdict": "unsupported", "score": 0.15, "reason": "Small model guessed wrong."})
        if model_key == "small":
            # Disagrees across temperatures -> low confidence at tier 0 and tier 1.
            return "Munich" if temperature == 0.0 else "Hamburg"
        # Stronger large model agrees across temperatures and matches verifier.
        return "Berlin"

    client = MockClient(cfg, response_fn=escalating_fn)
    pipeline = NeuroRoutePipeline(cfg, client, tracker=tracker, embedder=embedder)

    res = pipeline.run("What is the capital of Germany?", query_id="q_esc_success")

    assert res.query_type == "easy_factual"
    assert res.escalations == 2
    assert [a.template_id for a in res.attempts] == [
        "simple_factual_fast",
        "simple_factual_verified",
        "simple_factual_large_verified",
    ]
    assert [a.tier for a in res.attempts] == [0, 1, 2]
    assert res.chosen_graph == "simple_factual_large_verified"
    assert res.answer == "Berlin"
    assert res.low_confidence is False
    assert res.failed is False
    assert res.total_cost_usd > res.attempts[0].cost_usd
    assert any(s.get("name") == "escalate" for s in res.trace["steps"])

    db_trace = tracker.get_query_trace("q_esc_success")
    assert db_trace is not None
    assert db_trace["final"]["escalations"] == 2
    assert len(db_trace["attempts"]) == 3
    tracker.close()


def test_pipeline_stops_at_max_escalations_with_low_confidence_flag(tmp_path: Path) -> None:
    """When all tiers remain unverified/disagreeing, pipeline stops after max_escalations=2."""
    cfg = _load_mock_config()
    tracker = Tracker(cfg, db_path=tmp_path / "max_esc.db")
    embedder = HashingEmbedder(dimension=64)

    def stubborn_low_conf_fn(prompt: str, model_key: str, temperature: float, max_tokens: int) -> str:
        if model_key == "verifier":
            return json.dumps({"verdict": "unsupported", "score": 0.12, "reason": "Contradiction detected."})
        return "Alpha" if temperature == 0.0 else "Beta"

    client = MockClient(cfg, response_fn=stubborn_low_conf_fn)
    pipeline = NeuroRoutePipeline(cfg, client, tracker=tracker, embedder=embedder)

    res = pipeline.run("What is the capital of Utopia?", query_id="q_max_esc")

    assert res.escalations == 2
    assert len(res.attempts) == 3
    assert res.low_confidence is True
    assert res.failed is False
    assert res.answer == "Alpha"
    assert any(
        s.get("name") == "escalation_stopped" and s.get("reason") == "max_escalations_reached"
        for s in res.trace["steps"]
    )
    rows = [r for r in tracker.list_queries() if r["query_id"] == "q_max_esc"]
    assert rows[0]["outcome"] == "low_confidence"
    tracker.close()


def test_pipeline_enforces_initial_and_escalation_budget_limits(tmp_path: Path) -> None:
    """Budget mode blocks overly expensive initial or escalated graphs and records rejections."""
    cfg = _load_mock_config()
    tracker = Tracker(cfg, db_path=tmp_path / "budget.db")
    embedder = HashingEmbedder(dimension=64)

    # Case 1: Initial budget allows simple_factual_fast (~$0.00004) but cannot afford verifier (~$0.00032) on escalation.
    def disagreeing_small(prompt: str, model_key: str, temperature: float, max_tokens: int) -> str:
        return "Choice A" if temperature == 0.0 else "Choice B"

    pipeline = NeuroRoutePipeline(
        cfg,
        MockClient(cfg, response_fn=disagreeing_small),
        tracker=tracker,
        embedder=embedder,
    )
    tight_esc_res = pipeline.run(
        "What is the capital of Atlantis?",
        query_id="q_budget_esc",
        budget=BudgetConfig(max_cost_usd=0.00010, max_latency_ms=5000),
    )
    assert tight_esc_res.escalations == 0
    assert tight_esc_res.chosen_graph == "simple_factual_fast"
    assert tight_esc_res.budget_exhausted is True
    assert tight_esc_res.low_confidence is True
    assert any(s.get("name") == "escalation_blocked" for s in tight_esc_res.trace["steps"])
    assert len(tight_esc_res.trace["rejected_graphs"]) >= 1

    # Case 2: Impossible initial budget returns clean budget_exceeded failure with trace.
    impossible_res = pipeline.run(
        "What dosage of insulin should I take?",
        query_id="q_budget_init",
        budget=BudgetConfig(max_cost_usd=0.000001, max_latency_ms=10),
    )
    assert impossible_res.failed is True
    assert impossible_res.budget_exhausted is True
    assert impossible_res.chosen_graph == "none"
    assert len(impossible_res.trace["rejected_graphs"]) >= 1
    tracker.close()


def test_pipeline_handles_generation_failures_and_logs_errors(tmp_path: Path) -> None:
    """Provider failures on lower tier trigger escalation; total failure returns structured error."""
    cfg = _load_mock_config()
    tracker = Tracker(cfg, db_path=tmp_path / "failures.db")
    embedder = HashingEmbedder(dimension=64)

    class RecoveringClient:
        provider = "mock-recovering"

        def generate(
            self,
            prompt: str,
            model_key: str = "small",
            temperature: float = 0.0,
            max_tokens: int = 512,
        ) -> GenerationResult:
            if model_key == "small":
                raise ClientError("Small tier overloaded (503)")
            if model_key == "verifier":
                text = json.dumps({"verdict": "supported", "score": 0.92, "reason": "OK"})
            else:
                text = "Paris"
            return GenerationResult(
                text=text,
                tokens_in=20,
                tokens_out=5,
                latency_ms=150.0,
                provider=self.provider,
                model=cfg.models[model_key].name,
                model_key=model_key,
            )

    recovering_pipeline = NeuroRoutePipeline(
        cfg,
        RecoveringClient(),
        tracker=tracker,
        embedder=embedder,
    )
    recovered = recovering_pipeline.run("What is the capital of France?", query_id="q_recover")
    assert recovered.failed is False
    assert recovered.low_confidence is False
    assert recovered.escalations == 2
    assert recovered.attempts[0].template_id == "simple_factual_fast"
    assert recovered.attempts[0].error is not None
    assert recovered.attempts[1].template_id == "simple_factual_verified"
    assert recovered.attempts[1].error is not None
    assert recovered.chosen_graph == "simple_factual_large_verified"
    assert recovered.answer == "Paris"

    class TotalFailureClient:
        provider = "mock-down"

        def generate(
            self,
            prompt: str,
            model_key: str = "small",
            temperature: float = 0.0,
            max_tokens: int = 512,
        ) -> GenerationResult:
            raise ClientError(f"Service unavailable on {model_key}")

    down_pipeline = NeuroRoutePipeline(
        cfg,
        TotalFailureClient(),
        tracker=tracker,
        embedder=embedder,
    )
    failed_res = down_pipeline.run("What is the capital of France?", query_id="q_total_fail")
    assert failed_res.failed is True
    assert failed_res.answer == ""
    assert failed_res.low_confidence is True
    assert failed_res.escalations == 2
    assert failed_res.error is not None
    error_calls = [c for c in tracker.get_calls("q_total_fail") if c["status"] == "error"]
    assert len(error_calls) == 3
    query_rows = {r["query_id"]: r for r in tracker.list_queries()}
    assert query_rows["q_total_fail"]["outcome"] == "failed"
    tracker.close()


def test_pipeline_math_mismatch_escalates_and_fixes_answer(tmp_path: Path) -> None:
    """Math recompute mismatch at tier 1 escalates to tier 2 large model where answer matches."""
    cfg = _load_mock_config()
    tracker = Tracker(cfg, db_path=tmp_path / "math_esc.db")
    embedder = HashingEmbedder(dimension=64)

    def math_fn(prompt: str, model_key: str, temperature: float, max_tokens: int) -> str:
        if model_key == "verifier":
            if "42" in prompt:
                return json.dumps({"verdict": "supported", "score": 0.96, "reason": "6*7 equals 42."})
            return json.dumps({"verdict": "unsupported", "score": 0.10, "reason": "6*7 is not 41."})
        if model_key == "mid":
            return "41"
        return "42"

    pipeline = NeuroRoutePipeline(
        cfg,
        MockClient(cfg, response_fn=math_fn),
        tracker=tracker,
        embedder=embedder,
    )
    res = pipeline.run("Compute 6 * 7", query_id="q_math_esc")
    assert res.query_type == "math"
    assert res.escalations == 1
    assert [a.template_id for a in res.attempts] == [
        "math_calc_verified",
        "math_calc_large_verified",
    ]
    assert res.attempts[0].confidence_result.signals.math_matched is False
    assert res.attempts[1].confidence_result.signals.math_matched is True
    assert res.answer == "42"
    assert res.low_confidence is False
    tracker.close()
