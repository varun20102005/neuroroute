"""Evidence-based confidence estimation for NeuroRoute (Prompt 5)."""

from __future__ import annotations

import math
import re
import string
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from neuroroute.clients.base import ClientError, LLMClient
from neuroroute.config import AppConfig
from neuroroute.executor import ExecutionState
from neuroroute.signals import Embedder, HashingEmbedder
from neuroroute.tracker import Tracker, compute_cost

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_SPACE_RE = re.compile(r"\s+")

# Sensible fallback weights used before a calibration model (Prompt 6) is fitted.
DEFAULT_FALLBACK_WEIGHTS: dict[str, float] = {
    "bias": 0.20,
    "sample_agreement": 1.60,
    "math_recompute": 2.20,
    "grounding": 1.80,
    "verifier": 2.00,
    "calc_ok": 0.60,
    "math_mismatch_penalty": -3.50,
    "unsupported_claims_penalty": -2.50,
    "verifier_unsupported_penalty": -3.00,
}


def normalize_answer(text: str) -> str:
    """Normalize text by lowercasing, stripping punctuation, and collapsing whitespace."""
    cleaned = text.strip().lower().translate(_PUNCT_TABLE)
    return _SPACE_RE.sub(" ", cleaned).strip()


def is_short_answer(text: str) -> bool:
    """Return True when normalized text qualifies for exact-match agreement."""
    norm = normalize_answer(text)
    return len(norm.split()) <= 8 and len(norm) <= 64


def compute_sample_agreement(
    answer_a: str,
    answer_b: str,
    *,
    embedder: Embedder | None = None,
) -> tuple[float, str]:
    """Compare two answers via normalized exact match (short) or embedding cosine (long)."""
    norm_a = normalize_answer(answer_a)
    norm_b = normalize_answer(answer_b)
    if not norm_a or not norm_b:
        return 0.0, "empty_answer"

    if is_short_answer(answer_a) and is_short_answer(answer_b):
        return (1.0 if norm_a == norm_b else 0.0), "normalized_exact_match"

    active_embedder = embedder or HashingEmbedder(dimension=128)
    vectors = active_embedder.encode([norm_a, norm_b])
    v_a = vectors[0]
    v_b = vectors[1]
    norm_prod = float(np.linalg.norm(v_a) * np.linalg.norm(v_b))
    if norm_prod == 0.0:
        return 0.0, "embedding_cosine"
    sim = float(np.dot(v_a, v_b) / norm_prod)
    return round(max(0.0, min(1.0, sim)), 4), "embedding_cosine"


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


@dataclass(frozen=True)
class ConfidenceSignals:
    """Structured evidence signals extracted from an ExecutionState."""

    sample_agreement: float | None
    sample_agreement_method: str
    math_recompute_score: float | None
    math_matched: bool | None
    grounding_score: float | None
    retrieval_top_score: float | None
    verifier_score: float | None
    verifier_verdict: str | None
    calc_ok: bool | None
    is_risky: bool
    unsupported_claims: tuple[str, ...]
    available_evidence: tuple[str, ...]
    missing_evidence: tuple[str, ...]

    def to_feature_vector(self) -> list[float]:
        """Convert signals to a numeric vector with safe neutral defaults for missing evidence."""
        return [
            0.5 if self.sample_agreement is None else float(self.sample_agreement),
            0.5 if self.math_recompute_score is None else float(self.math_recompute_score),
            0.5 if self.grounding_score is None else float(self.grounding_score),
            0.5 if self.verifier_score is None else float(self.verifier_score),
            1.0 if (self.math_matched is False) else 0.0,
            1.0 if self.unsupported_claims else 0.0,
            1.0 if (self.verifier_verdict == "unsupported") else 0.0,
            1.0 if self.is_risky else 0.0,
        ]


@dataclass(frozen=True)
class ConfidenceResult:
    """Structured confidence assessment returned by ConfidenceEstimator."""

    confidence: float
    threshold: float
    accepted: bool
    used_fallback_weights: bool
    signals: ConfidenceSignals
    evidence_details: Mapping[str, Any]
    sample_call_cost_usd: float
    sample_call_ms: float
    reason: str

    def to_trace_dict(self) -> dict[str, Any]:
        """Serialize confidence result cleanly for TRD section 5 traces."""
        return {
            "confidence": round(self.confidence, 4),
            "threshold": round(self.threshold, 4),
            "accepted": self.accepted,
            "decision": "accept" if self.accepted else "escalate",
            "used_fallback_weights": self.used_fallback_weights,
            "available_evidence": list(self.signals.available_evidence),
            "missing_evidence": list(self.signals.missing_evidence),
            "sample_agreement": self.signals.sample_agreement,
            "sample_agreement_method": self.signals.sample_agreement_method,
            "math_matched": self.signals.math_matched,
            "grounding_score": self.signals.grounding_score,
            "verifier_verdict": self.signals.verifier_verdict,
            "verifier_score": self.signals.verifier_score,
            "unsupported_claims": list(self.signals.unsupported_claims),
            "sample_call_cost_usd": round(self.sample_call_cost_usd, 8),
            "sample_call_ms": round(self.sample_call_ms, 3),
            "reason": self.reason,
        }


def _infer_primary_model_key(state: ExecutionState) -> str:
    """Infer which model generated state.answer from completed execution steps."""
    for step in reversed(state.steps):
        if step.get("name") == "generate" and step.get("status") == "ok":
            mk = step.get("model")
            if isinstance(mk, str) and mk:
                return mk
    return "small"


def _format_sample_prompt(state: ExecutionState) -> str:
    """Build the same generation prompt used by GraphExecutor without leaking prior_answer."""
    if not state.passages:
        return f"Question: {state.query}"
    context_lines = "\n".join(f"[{idx + 1}] {p.text}" for idx, p in enumerate(state.passages[:3]))
    return f"Use the following passages to answer accurately:\n{context_lines}\n\nQuestion: {state.query}"


class ConfidenceEstimator:
    """Combines task-specific verification evidence and sample agreement into confidence."""

    def __init__(
        self,
        config: AppConfig,
        *,
        embedder: Embedder | None = None,
        weights: Mapping[str, float] | None = None,
        threshold: float | None = None,
    ) -> None:
        self._config = config
        self._embedder = embedder or HashingEmbedder(dimension=128)
        self._weights = dict(DEFAULT_FALLBACK_WEIGHTS)
        if weights is not None:
            self._weights.update(weights)
        self._threshold = (
            config.thresholds.acceptance_confidence if threshold is None else float(threshold)
        )
        self._fitted_model: Any = None

    @property
    def threshold(self) -> float:
        return self._threshold

    def set_calibrated_model(self, model: Any, *, threshold: float | None = None) -> None:
        """Attach an externally fitted model (Prompt 6 calibration hook)."""
        self._fitted_model = model
        if threshold is not None:
            self._threshold = float(threshold)

    def _compute_fallback_probability(self, signals: ConfidenceSignals) -> tuple[float, str]:
        """Combine present signals using centered fallback weights; missing signals stay neutral."""
        if not signals.available_evidence:
            return 0.50, "No verification evidence available; returning conservative baseline."

        z = self._weights["bias"]
        reasons: list[str] = []

        if signals.sample_agreement is not None:
            z += (signals.sample_agreement - 0.5) * 2.0 * self._weights["sample_agreement"]
            reasons.append(f"sample_agreement={signals.sample_agreement:.2f}")

        if signals.math_recompute_score is not None:
            z += (signals.math_recompute_score - 0.5) * 2.0 * self._weights["math_recompute"]
            if signals.math_matched is False:
                z += self._weights["math_mismatch_penalty"]
                reasons.append("math_recompute=mismatch")
            else:
                reasons.append(f"math_recompute={signals.math_recompute_score:.2f}")
        elif signals.calc_ok is not None:
            z += (1.0 if signals.calc_ok else -1.0) * self._weights["calc_ok"]
            reasons.append(f"calc_ok={signals.calc_ok}")

        if signals.grounding_score is not None:
            z += (signals.grounding_score - 0.5) * 2.0 * self._weights["grounding"]
            if signals.unsupported_claims:
                unsupported_ratio = 1.0 - signals.grounding_score
                z += max(0.25, unsupported_ratio) * self._weights["unsupported_claims_penalty"]
                reasons.append(f"unsupported_claims={len(signals.unsupported_claims)}")
            else:
                reasons.append(f"grounding={signals.grounding_score:.2f}")

        if signals.verifier_score is not None:
            z += (signals.verifier_score - 0.5) * 2.0 * self._weights["verifier"]
            if signals.verifier_verdict == "unsupported":
                z += self._weights["verifier_unsupported_penalty"]
            reasons.append(f"verifier={signals.verifier_verdict}:{signals.verifier_score:.2f}")

        prob = _sigmoid(z)

        if signals.is_risky and signals.verifier_verdict != "supported":
            prob = min(prob, 0.50)
            reasons.append("risk_gate_unverified_cap")

        return round(max(0.0, min(1.0, prob)), 4), "; ".join(reasons)

    def evaluate(
        self,
        state: ExecutionState,
        *,
        client: LLMClient | None = None,
        tracker: Tracker | None = None,
        model_key: str | None = None,
        compute_sample_agreement_flag: bool = True,
        sample_temperature: float = 0.7,
    ) -> ConfidenceResult:
        """Evaluate execution evidence and return a structured ConfidenceResult."""
        if not state.answer.strip():
            empty_signals = ConfidenceSignals(
                sample_agreement=None,
                sample_agreement_method="missing_answer",
                math_recompute_score=None,
                math_matched=None,
                grounding_score=None,
                retrieval_top_score=(
                    max(state.retrieval_scores) if state.retrieval_scores else None
                ),
                verifier_score=None,
                verifier_verdict=None,
                calc_ok=state.calc_result.ok if state.calc_result is not None else None,
                is_risky=(
                    state.risk_assessment.is_risky if state.risk_assessment is not None else False
                ),
                unsupported_claims=(),
                available_evidence=(),
                missing_evidence=("answer", "sample_agreement", "math_recompute", "grounding", "verifier"),
            )
            return ConfidenceResult(
                confidence=0.10,
                threshold=self._threshold,
                accepted=False,
                used_fallback_weights=self._fitted_model is None,
                signals=empty_signals,
                evidence_details={"answer_present": False},
                sample_call_cost_usd=0.0,
                sample_call_ms=0.0,
                reason="Empty or failed answer cannot be accepted.",
            )

        available: list[str] = []
        missing: list[str] = []
        evidence_details: dict[str, Any] = {}

        # 1. Sample agreement (use precomputed state.sample_agreement or draw second sample at temp 0.7)
        sample_agreement = state.sample_agreement
        agreement_method = "precomputed" if sample_agreement is not None else "unavailable"
        sample_cost = 0.0
        sample_ms = 0.0

        if sample_agreement is None and compute_sample_agreement_flag and client is not None:
            resolved_mk = model_key or _infer_primary_model_key(state)
            prompt = _format_sample_prompt(state)
            try:
                sample_res = client.generate(
                    prompt,
                    model_key=resolved_mk,
                    temperature=sample_temperature,
                    max_tokens=512,
                )
                sample_ms = float(sample_res.latency_ms)
                if tracker is not None:
                    sample_cost = tracker.log_call(sample_res, query_id=state.query_id).cost_usd
                else:
                    sample_cost = compute_cost(
                        sample_res.tokens_in,
                        sample_res.tokens_out,
                        self._config.get_price(sample_res.model),
                    )
                sample_agreement, agreement_method = compute_sample_agreement(
                    state.answer,
                    sample_res.text,
                    embedder=self._embedder,
                )
            except ClientError as exc:
                sample_agreement = None
                agreement_method = "sample_error"
                evidence_details["sample_error"] = str(exc)

        if sample_agreement is not None:
            available.append("sample_agreement")
            evidence_details["sample_agreement"] = {
                "score": sample_agreement,
                "method": agreement_method,
                "temperature": sample_temperature,
            }
        else:
            missing.append("sample_agreement")

        # 2. Math recomputation / calculator evidence
        math_score: float | None = None
        math_matched: bool | None = None
        calc_ok: bool | None = state.calc_result.ok if state.calc_result is not None else None
        if state.recompute_result is not None:
            available.append("math_recompute")
            math_score = float(state.recompute_result.score)
            math_matched = bool(state.recompute_result.matched)
            evidence_details["math_recompute"] = {
                "ok": state.recompute_result.ok,
                "matched": state.recompute_result.matched,
                "score": math_score,
                "computed_value": state.recompute_result.computed_value,
                "answer_value": state.recompute_result.answer_value,
                "reason": state.recompute_result.reason,
            }
        else:
            missing.append("math_recompute")
            if calc_ok is not None:
                available.append("calculator_tool")
                evidence_details["calculator_tool"] = {
                    "ok": calc_ok,
                    "value": state.calc_result.value if state.calc_result else None,
                }

        # 3. Retrieval grounding evidence
        grounding_score: float | None = None
        unsupported_claims: tuple[str, ...] = ()
        retrieval_top_score = max(state.retrieval_scores) if state.retrieval_scores else None
        if state.grounding_result is not None:
            available.append("grounding")
            grounding_score = float(state.grounding_result.score)
            unsupported_claims = tuple(state.grounding_result.unsupported_claims)
            evidence_details["grounding"] = {
                "grounded": state.grounding_result.grounded,
                "score": grounding_score,
                "total_claims": state.grounding_result.total_claims,
                "unsupported_claims": list(unsupported_claims),
            }
        else:
            missing.append("grounding")

        # 4. Independent verifier evidence
        verifier_score: float | None = None
        verifier_verdict: str | None = None
        if state.verifier_result is not None:
            available.append("verifier")
            verifier_score = float(state.verifier_result.score)
            verifier_verdict = str(state.verifier_result.verdict)
            evidence_details["verifier"] = {
                "verdict": verifier_verdict,
                "score": verifier_score,
                "reason": state.verifier_result.reason,
            }
        else:
            missing.append("verifier")

        # 5. Risk gate state
        is_risky = state.risk_assessment.is_risky if state.risk_assessment is not None else False
        if state.risk_assessment is not None:
            evidence_details["risk_gate"] = {
                "is_risky": is_risky,
                "score": state.risk_assessment.score,
                "categories": list(state.risk_assessment.categories),
            }

        signals = ConfidenceSignals(
            sample_agreement=sample_agreement,
            sample_agreement_method=agreement_method,
            math_recompute_score=math_score,
            math_matched=math_matched,
            grounding_score=grounding_score,
            retrieval_top_score=retrieval_top_score,
            verifier_score=verifier_score,
            verifier_verdict=verifier_verdict,
            calc_ok=calc_ok,
            is_risky=is_risky,
            unsupported_claims=unsupported_claims,
            available_evidence=tuple(available),
            missing_evidence=tuple(missing),
        )

        used_fallback = self._fitted_model is None
        if self._fitted_model is not None:
            vec = np.asarray([signals.to_feature_vector()], dtype=np.float64)
            prob = round(float(self._fitted_model.predict_proba(vec)[0, 1]), 4)
            if is_risky and verifier_verdict != "supported":
                prob = min(prob, 0.50)
            reason = "Calibrated model probability."
        else:
            prob, reason = self._compute_fallback_probability(signals)

        accepted = prob >= self._threshold
        return ConfidenceResult(
            confidence=prob,
            threshold=self._threshold,
            accepted=accepted,
            used_fallback_weights=used_fallback,
            signals=signals,
            evidence_details=evidence_details,
            sample_call_cost_usd=round(sample_cost, 8),
            sample_call_ms=round(sample_ms, 3),
            reason=reason,
        )

    def as_executor_fn(
        self,
        *,
        client: LLMClient | None = None,
        tracker: Tracker | None = None,
        model_key: str | None = None,
        compute_sample_agreement_flag: bool = True,
        sample_temperature: float = 0.7,
    ):
        """Return a ConfidenceFn compatible with GraphExecutor(confidence_fn=...)."""

        def _score(state: ExecutionState) -> float:
            res = self.evaluate(
                state,
                client=client,
                tracker=tracker,
                model_key=model_key,
                compute_sample_agreement_flag=compute_sample_agreement_flag,
                sample_temperature=sample_temperature,
            )
            state.sample_agreement = res.signals.sample_agreement
            state.total_cost_usd += res.sample_call_cost_usd
            state.extra_signals["confidence_result"] = res
            return res.confidence

        return _score
