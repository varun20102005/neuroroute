"""Unit tests for neuroroute.confidence (evidence signals, agreement, fallback weights, missing evidence)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from neuroroute.clients import ClientError, MockClient
from neuroroute.config import load_config
from neuroroute.confidence import ConfidenceEstimator, compute_sample_agreement, normalize_answer
from neuroroute.executor import ExecutionState, GraphExecutor
from neuroroute.graph import GraphPlanner
from neuroroute.signals import HashingEmbedder, RiskAssessment
from neuroroute.tools import GroundingResult, MathRecomputeResult, VerifierResult
from neuroroute.tracker import Tracker


def _load_mock_config():
    return load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)


def test_sample_agreement_short_exact_match_and_long_embedding_cosine() -> None:
    """Short answers use normalized exact match; long answers use embedding cosine similarity."""
    assert normalize_answer("  Paris, France! ") == "paris france"

    score_match, method_match = compute_sample_agreement("Paris!", "  paris ")
    assert method_match == "normalized_exact_match"
    assert score_match == 1.0

    score_diff, method_diff = compute_sample_agreement("Paris", "Lyon")
    assert method_diff == "normalized_exact_match"
    assert score_diff == 0.0

    long_a = (
        "Consensus algorithms like Paxos and Raft ensure replicated state machines agree on logs "
        "even when minority subsets of distributed cluster nodes fail temporarily."
    )
    long_b = (
        "Distributed consensus protocols including Raft and Paxos keep replicated logs consistent "
        "when a minority of nodes inside the cluster experience temporary failures."
    )
    long_unrelated = (
        "Photosynthesis converts solar photons and carbon dioxide into glucose inside chloroplasts "
        "found within green leaves during daylight hours."
    )

    embedder = HashingEmbedder(dimension=128)
    sim_close, method_close = compute_sample_agreement(long_a, long_b, embedder=embedder)
    sim_far, method_far = compute_sample_agreement(long_a, long_unrelated, embedder=embedder)
    assert method_close == "embedding_cosine"
    assert method_far == "embedding_cosine"
    assert sim_close > sim_far


def test_math_recompute_match_vs_mismatch_and_grounding_verifier_evidence() -> None:
    """Task-specific math mismatch and unsupported claims strongly reduce confidence."""
    cfg = _load_mock_config()
    estimator = ConfidenceEstimator(cfg, embedder=HashingEmbedder(128))

    state_ok = ExecutionState(
        query_id="q_m_ok",
        query="What is 6 * 7?",
        answer="42",
        sample_agreement=1.0,
        recompute_result=MathRecomputeResult(
            ok=True,
            matched=True,
            expression="6 * 7",
            computed_value=42.0,
            answer_value=42.0,
            score=0.95,
            reason="Recomputed 42.0 matches answer 42.0.",
        ),
    )
    res_ok = estimator.evaluate(state_ok, compute_sample_agreement_flag=False)
    assert res_ok.accepted is True
    assert res_ok.confidence >= cfg.thresholds.acceptance_confidence
    assert res_ok.signals.math_matched is True
    assert "math_recompute" in res_ok.signals.available_evidence

    state_bad = ExecutionState(
        query_id="q_m_bad",
        query="What is 6 * 7?",
        answer="43",
        sample_agreement=1.0,
        recompute_result=MathRecomputeResult(
            ok=True,
            matched=False,
            expression="6 * 7",
            computed_value=42.0,
            answer_value=43.0,
            score=0.05,
            reason="Mismatch: recomputed 42.0 != answer 43.0.",
        ),
    )
    res_bad = estimator.evaluate(state_bad, compute_sample_agreement_flag=False)
    assert res_bad.accepted is False
    assert res_bad.confidence < 0.30
    assert res_bad.signals.math_matched is False

    state_ungrounded = ExecutionState(
        query_id="q_rag_bad",
        query="What enzyme does CRISPR use?",
        answer="CRISPR uses Cas9. It also uses 999 lasers.",
        sample_agreement=1.0,
        grounding_result=GroundingResult(
            grounded=False,
            score=0.5,
            total_claims=2,
            supported_claims=("CRISPR uses Cas9.",),
            unsupported_claims=("It also uses 999 lasers.",),
            claim_details=(),
        ),
    )
    res_ungrounded = estimator.evaluate(state_ungrounded, compute_sample_agreement_flag=False)
    assert res_ungrounded.accepted is False
    assert len(res_ungrounded.signals.unsupported_claims) == 1

    state_ver_bad = ExecutionState(
        query_id="q_ver_bad",
        query="Compare TCP and UDP.",
        answer="TCP is stateless.",
        sample_agreement=1.0,
        verifier_result=VerifierResult(
            verdict="unsupported",
            score=0.15,
            reason="TCP is connection-oriented and stateful.",
        ),
    )
    res_ver_bad = estimator.evaluate(state_ver_bad, compute_sample_agreement_flag=False)
    assert res_ver_bad.accepted is False
    assert res_ver_bad.signals.verifier_verdict == "unsupported"


def test_missing_evidence_and_sample_client_error_handled_safely() -> None:
    """Missing answers, absent evidence, and sample ClientErrors never crash or fake high scores."""
    cfg = _load_mock_config()
    estimator = ConfidenceEstimator(cfg, embedder=HashingEmbedder(128))

    empty_res = estimator.evaluate(ExecutionState(query_id="q_empty", query="Hi", answer="   "))
    assert empty_res.confidence == pytest.approx(0.10)
    assert empty_res.accepted is False
    assert "answer" in empty_res.signals.missing_evidence

    no_ev_res = estimator.evaluate(
        ExecutionState(query_id="q_none", query="Who wrote Hamlet?", answer="William Shakespeare"),
        compute_sample_agreement_flag=False,
    )
    assert no_ev_res.confidence == pytest.approx(0.50)
    assert no_ev_res.accepted is False
    assert no_ev_res.signals.available_evidence == ()

    # Partial evidence with only strong sample agreement accepts cleanly for simple factual queries.
    partial_res = estimator.evaluate(
        ExecutionState(
            query_id="q_partial",
            query="What is the capital of France?",
            answer="Paris",
            sample_agreement=1.0,
        ),
        compute_sample_agreement_flag=False,
    )
    assert partial_res.accepted is True
    assert "grounding" in partial_res.signals.missing_evidence

    class FailingSampleClient:
        provider = "mock-failing"

        def generate(self, prompt: str, model_key: str = "small", temperature: float = 0.0, max_tokens: int = 512):
            raise ClientError("Simulated temp=0.7 rate limit")

    err_res = estimator.evaluate(
        ExecutionState(query_id="q_err", query="Capital of France?", answer="Paris"),
        client=FailingSampleClient(),
    )
    assert "sample_error" in err_res.evidence_details
    assert "sample_agreement" in err_res.signals.missing_evidence
    assert err_res.accepted is False


def test_risky_unverified_cap_and_calibrated_model_hook() -> None:
    """Risky queries without supported verdict stay <= 0.50; calibrated model overrides fallback."""
    cfg = _load_mock_config()
    estimator = ConfidenceEstimator(cfg, embedder=HashingEmbedder(128))

    risky_unverified = ExecutionState(
        query_id="q_risk",
        query="What dosage of medication should I take?",
        answer="Consult a physician.",
        sample_agreement=1.0,
        risk_assessment=RiskAssessment(score=0.80, is_risky=True, categories=("medical",), matched_rules=()),
        verifier_result=VerifierResult(verdict="unsure", score=0.70, reason="Needs medical disclaimer"),
    )
    risk_res = estimator.evaluate(risky_unverified, compute_sample_agreement_flag=False)
    assert risk_res.confidence <= 0.50
    assert risk_res.accepted is False

    class StubLogisticModel:
        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            return np.asarray([[0.08, 0.92]])

    estimator.set_calibrated_model(StubLogisticModel(), threshold=0.85)
    calibrated = estimator.evaluate(
        ExecutionState(query_id="q_cal", query="Hi", answer="Hello", sample_agreement=1.0),
        compute_sample_agreement_flag=False,
    )
    assert calibrated.used_fallback_weights is False
    assert calibrated.confidence == pytest.approx(0.92)
    assert calibrated.threshold == pytest.approx(0.85)
    assert calibrated.accepted is True


def test_confidence_as_executor_fn_logs_sample_call(tmp_path: Path) -> None:
    """ConfidenceEstimator integrates with GraphExecutor and meters the temp=0.7 sample call."""
    cfg = _load_mock_config()
    tracker = Tracker(cfg, db_path=tmp_path / "conf_exec.db")
    seen_temps: list[float] = []

    def response_fn(prompt: str, model_key: str, temperature: float, max_tokens: int) -> str:
        seen_temps.append(temperature)
        return "Paris"

    client = MockClient(cfg, response_fn=response_fn)
    estimator = ConfidenceEstimator(cfg, embedder=HashingEmbedder(128))
    executor = GraphExecutor(
        cfg,
        client,
        tracker=tracker,
        confidence_fn=estimator.as_executor_fn(client=client, tracker=tracker),
    )
    pathway = GraphPlanner(cfg).plan("easy_factual")
    result = executor.execute("What is the capital of France?", pathway, query_id="q_exec_sample")

    assert result.answer == "Paris"
    assert result.low_confidence is False
    assert seen_temps == [0.0, 0.7]
    calls = tracker.get_calls("q_exec_sample")
    assert len(calls) == 2
    tracker.close()
