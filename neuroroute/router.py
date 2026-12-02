"""Query-type router: logistic regression classifier, Stage 2 LLM fallback, and cold-start labeller."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from neuroroute.clients.base import ClientError, GenerationResult, LLMClient
from neuroroute.config import AppConfig
from neuroroute.signals import QuerySignals, SignalExtractor
from neuroroute.tracker import Tracker, compute_cost

QUERY_TYPES: tuple[str, ...] = (
    "easy_factual",
    "document_question",
    "math",
    "complex_reasoning",
    "risky",
)

_LABEL_ALIASES: dict[str, str] = {
    "easy_factual": "easy_factual",
    "easy factual": "easy_factual",
    "simple_factual": "easy_factual",
    "simple factual": "easy_factual",
    "easy": "easy_factual",
    "document_question": "document_question",
    "document question": "document_question",
    "document": "document_question",
    "rag": "document_question",
    "math": "math",
    "arithmetic": "math",
    "complex_reasoning": "complex_reasoning",
    "complex reasoning": "complex_reasoning",
    "reasoning": "complex_reasoning",
    "hard": "complex_reasoning",
    "risky": "risky",
    "risk": "risky",
}

_FALLBACK_PROMPT_TEMPLATE = """Classify the user query into exactly one query_type from:
["easy_factual", "document_question", "math", "complex_reasoning", "risky"].
Respond with strict JSON only, with keys "query_type" (string) and "needs_retrieval" (boolean).
Do not include explanations or markdown.

Query: {query}"""


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision and router overhead metadata."""

    query_type: str
    probability: float
    needs_retrieval: bool
    llm_fallback_used: bool
    router_ms: float
    fallback_cost_usd: float = 0.0
    stage1_query_type: str = ""
    stage1_probability: float = 0.0
    risk_override: bool = False
    used_cold_start: bool = False
    class_probabilities: dict[str, float] | None = None
    fallback_result: GenerationResult | None = None

    def to_trace_dict(self) -> dict[str, Any]:
        """Serialize routing metadata for TRD section 5 query traces."""
        return {
            "tier": self.query_type,
            "prob": round(self.probability, 4),
            "llm_fallback_used": self.llm_fallback_used,
            "router_ms": round(self.router_ms, 3),
            "fallback_cost_usd": self.fallback_cost_usd,
            "needs_retrieval": self.needs_retrieval,
            "risk_override": self.risk_override,
            "used_cold_start": self.used_cold_start,
        }


@dataclass(frozen=True)
class RouterTrainResult:
    """Summary returned after training the Stage 1 logistic regression router."""

    samples: int
    classes: tuple[str, ...]
    train_accuracy: float


def normalize_query_type(raw_label: str) -> str:
    """Normalize query type variants to one of QUERY_TYPES."""
    cleaned = re.sub(r"[\s\-]+", "_", raw_label.strip().lower())
    if cleaned in _LABEL_ALIASES:
        return _LABEL_ALIASES[cleaned]
    spaced = raw_label.strip().lower()
    if spaced in _LABEL_ALIASES:
        return _LABEL_ALIASES[spaced]
    raise ValueError(f"Unknown query type: {raw_label!r}. Expected one of {QUERY_TYPES}.")


def cold_start_predict(
    query: str,
    signals: QuerySignals,
    *,
    retrieval_threshold: float = 0.35,
) -> tuple[str, float]:
    """Rule-based cold-start predictor returning (query_type, pseudo_probability)."""
    if signals.is_risky:
        return "risky", max(0.85, signals.risk_score)

    if signals.has_document_ref or signals.retrieval_similarity >= retrieval_threshold:
        conf = 0.85 if (signals.has_document_ref and signals.retrieval_similarity >= retrieval_threshold) else 0.72
        return "document_question", conf

    math_word = bool(re.search(r"\b(?:calculate|compute|solve|sum|product|equation|percent)\b", query, re.I))
    if (signals.has_numbers and signals.has_operators) or (signals.has_numbers and math_word):
        return "math", 0.84

    if signals.has_reasoning_keywords and signals.token_length >= 10:
        return "complex_reasoning", 0.72

    if signals.has_reasoning_keywords or signals.token_length >= 25:
        # Borderline reasoning queries intentionally stay below 0.60 to allow LLM fallback.
        return "complex_reasoning", 0.52

    if signals.token_length <= 14 and not signals.has_numbers and not signals.has_operators:
        return "easy_factual", 0.80

    return "easy_factual", 0.55


def cold_start_label(
    query: str,
    signals: QuerySignals,
    *,
    retrieval_threshold: float = 0.35,
) -> str:
    """Assign a deterministic rule-based query type label for cold-start training."""
    label, _ = cold_start_predict(query, signals, retrieval_threshold=retrieval_threshold)
    return label


def _parse_fallback_json(raw_text: str) -> tuple[str, bool] | None:
    """Extract (query_type, needs_retrieval) from strict JSON output."""
    text = raw_text.strip()
    fence_match = re.search(r"\{.*\}", text, re.S)
    if fence_match:
        text = fence_match.group(0)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, Mapping):
        return None
    raw_type = payload.get("query_type")
    if not isinstance(raw_type, str):
        return None
    try:
        qtype = normalize_query_type(raw_type)
    except ValueError:
        return None
    needs_ret = bool(payload.get("needs_retrieval", qtype == "document_question"))
    return qtype, needs_ret


def _extract_training_item(
    item: Mapping[str, Any] | tuple[str, str],
) -> tuple[str, str, float | None, QuerySignals | None]:
    """Normalize a training log entry into (query, label, retrieval_similarity, signals)."""
    if isinstance(item, tuple):
        if len(item) != 2:
            raise ValueError("Tuple training entries must be (query, label).")
        return str(item[0]), normalize_query_type(str(item[1])), None, None

    query = item.get("query") or item.get("query_text")
    label = item.get("label") or item.get("query_type") or item.get("cheapest_correct_type")
    if not isinstance(query, str) or not isinstance(label, str):
        raise ValueError("Mapping training entries must contain query/query_text and label/query_type.")
    sim = item.get("retrieval_similarity")
    precomputed = item.get("signals")
    return (
        query,
        normalize_query_type(label),
        None if sim is None else float(sim),
        precomputed if isinstance(precomputed, QuerySignals) else None,
    )


class QueryRouter:
    """Two-stage query-type router with logistic regression and Stage 2 LLM fallback."""

    def __init__(
        self,
        config: AppConfig,
        extractor: SignalExtractor,
        *,
        client: LLMClient | None = None,
        tracker: Tracker | None = None,
    ) -> None:
        self._config = config
        self._extractor = extractor
        self._client = client
        self._tracker = tracker
        self._scaler: StandardScaler | None = None
        self._classifier: LogisticRegression | None = None

    @property
    def is_trained(self) -> bool:
        """Return True when the Stage 1 logistic regression classifier is fitted."""
        return self._classifier is not None and self._scaler is not None

    def train(self, labelled_logs: Sequence[Mapping[str, Any] | tuple[str, str]]) -> RouterTrainResult:
        """Fit the Stage 1 logistic regression classifier on labelled query logs."""
        if len(labelled_logs) < 2:
            raise ValueError("Need at least 2 labelled logs to train the router.")

        parsed = [_extract_training_item(item) for item in labelled_logs]
        labels = [item[1] for item in parsed]
        distinct = tuple(sorted(set(labels)))
        if len(distinct) < 2:
            raise ValueError("Need at least 2 distinct query_type classes to train the router.")

        feature_rows: list[np.ndarray] = []
        pending_indices: list[int] = []
        pending_queries: list[str] = []
        pending_sims: list[float] = []

        for idx, (query, _, sim, pre_signals) in enumerate(parsed):
            if pre_signals is not None:
                feature_rows.append(pre_signals.to_feature_vector())
            else:
                feature_rows.append(np.empty(0, dtype=np.float32))
                pending_indices.append(idx)
                pending_queries.append(query)
                pending_sims.append(0.0 if sim is None else sim)

        if pending_queries:
            extracted = self._extractor.extract_batch(
                pending_queries,
                retrieval_similarities=pending_sims,
            )
            for idx, sig in zip(pending_indices, extracted):
                feature_rows[idx] = sig.to_feature_vector()

        x_matrix = np.vstack(feature_rows)
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_matrix)

        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(x_scaled, labels)

        self._scaler = scaler
        self._classifier = clf
        train_acc = float(clf.score(x_scaled, labels))
        return RouterTrainResult(
            samples=len(labels),
            classes=tuple(str(c) for c in clf.classes_),
            train_accuracy=round(train_acc, 4),
        )

    def _stage1_predict(
        self,
        query: str,
        signals: QuerySignals,
    ) -> tuple[str, float, dict[str, float] | None, bool]:
        if self._classifier is not None and self._scaler is not None:
            vec = signals.to_feature_vector().reshape(1, -1)
            probs = self._classifier.predict_proba(self._scaler.transform(vec))[0]
            classes = [str(c) for c in self._classifier.classes_]
            prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
            best_idx = int(np.argmax(probs))
            return classes[best_idx], float(probs[best_idx]), prob_map, False

        label, prob = cold_start_predict(
            query,
            signals,
            retrieval_threshold=self._config.thresholds.retrieval_similarity_min,
        )
        return label, prob, None, True

    def _run_llm_fallback(
        self,
        query: str,
        *,
        query_id: str | None = None,
    ) -> tuple[str, bool, GenerationResult, float] | None:
        if self._client is None:
            return None
        prompt = _FALLBACK_PROMPT_TEMPLATE.format(query=query)
        try:
            result = self._client.generate(
                prompt=prompt,
                model_key="small",
                temperature=0.0,
                max_tokens=128,
            )
        except ClientError:
            return None

        if self._tracker is not None:
            record = self._tracker.log_call(result, query_id=query_id)
            cost_usd = record.cost_usd
        else:
            cost_usd = compute_cost(
                result.tokens_in,
                result.tokens_out,
                self._config.get_price(result.model),
            )

        parsed = _parse_fallback_json(result.text)
        if parsed is None:
            return None
        qtype, needs_ret = parsed
        return qtype, needs_ret, result, cost_usd

    def route(
        self,
        query: str,
        *,
        signals: QuerySignals | None = None,
        retrieval_similarity: float | None = None,
        query_id: str | None = None,
    ) -> RouteDecision:
        """Predict query type in Stage 1, falling back to the small LLM below threshold."""
        start = time.perf_counter()
        resolved_signals = signals or self._extractor.extract(
            query,
            retrieval_similarity=retrieval_similarity,
        )

        stage1_type, stage1_prob, class_probs, used_cold_start = self._stage1_predict(
            query,
            resolved_signals,
        )
        final_type = stage1_type
        final_prob = stage1_prob
        needs_retrieval = resolved_signals.needs_retrieval or stage1_type == "document_question"
        llm_fallback_used = False
        fallback_cost = 0.0
        fallback_result: GenerationResult | None = None
        risk_override = False

        if resolved_signals.is_risky:
            if final_type != "risky":
                risk_override = True
            final_type = "risky"
            final_prob = max(final_prob, resolved_signals.risk_score)
        elif stage1_prob < self._config.thresholds.router_confidence_min:
            fallback = self._run_llm_fallback(query, query_id=query_id)
            if fallback is not None:
                fb_type, fb_needs_ret, fallback_result, fallback_cost = fallback
                llm_fallback_used = True
                final_type = fb_type
                needs_retrieval = needs_retrieval or fb_needs_ret
                if resolved_signals.is_risky and final_type != "risky":
                    final_type = "risky"
                    risk_override = True

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if fallback_result is not None:
            # For MockClient, add simulated model latency if wall time was near zero.
            elapsed_ms = max(elapsed_ms, fallback_result.latency_ms)

        return RouteDecision(
            query_type=final_type,
            probability=round(final_prob, 4),
            needs_retrieval=needs_retrieval,
            llm_fallback_used=llm_fallback_used,
            router_ms=round(elapsed_ms, 3),
            fallback_cost_usd=fallback_cost,
            stage1_query_type=stage1_type,
            stage1_probability=round(stage1_prob, 4),
            risk_override=risk_override,
            used_cold_start=used_cold_start,
            class_probabilities=class_probs,
            fallback_result=fallback_result,
        )


def train(
    labelled_logs: Sequence[Mapping[str, Any] | tuple[str, str]],
    config: AppConfig,
    *,
    extractor: SignalExtractor | None = None,
    client: LLMClient | None = None,
    tracker: Tracker | None = None,
) -> tuple[QueryRouter, RouterTrainResult]:
    """Convenience function to construct and train a QueryRouter from labelled logs."""
    resolved_extractor = extractor or SignalExtractor(config)
    router = QueryRouter(config, resolved_extractor, client=client, tracker=tracker)
    result = router.train(labelled_logs)
    return router, result
