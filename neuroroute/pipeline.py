"""End-to-end NeuroRoute orchestration loop with confidence estimation and escalation."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping

from neuroroute.clients.base import LLMClient
from neuroroute.config import AppConfig, BudgetConfig
from neuroroute.confidence import ConfidenceEstimator, ConfidenceResult, ConfidenceSignals
from neuroroute.executor import ExecutionState, GraphExecutor
from neuroroute.graph import BudgetExceededError, GraphPlanner, PlannedPathway
from neuroroute.retrieval import Retriever
from neuroroute.router import QueryRouter, RouteDecision
from neuroroute.signals import Embedder, QuerySignals, RiskGate, SignalExtractor
from neuroroute.tracker import Tracker, build_trace


@dataclass(frozen=True)
class AttemptRecord:
    """Summary of a single graph planning + execution + confidence attempt."""

    attempt_index: int
    template_id: str
    tier: int
    answer: str
    confidence: float
    accepted: bool
    cost_usd: float
    latency_ms: float
    confidence_result: ConfidenceResult
    steps: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    parallel_waves: tuple[tuple[str, ...], ...] = field(default_factory=tuple)
    rejected_graphs: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    error: str | None = None

    def to_trace_dict(self) -> dict[str, Any]:
        """Serialize attempt metadata cleanly for trace storage."""
        payload: dict[str, Any] = {
            "attempt_index": self.attempt_index,
            "template_id": self.template_id,
            "tier": self.tier,
            "confidence": round(self.confidence, 4),
            "accepted": self.accepted,
            "cost_usd": round(self.cost_usd, 8),
            "latency_ms": round(self.latency_ms, 3),
            "parallel_waves": [list(w) for w in self.parallel_waves],
            "confidence_details": self.confidence_result.to_trace_dict(),
        }
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class PipelineResult:
    """Structured end-to-end result returned by NeuroRoutePipeline.run."""

    query_id: str
    answer: str
    route: RouteDecision
    query_type: str
    chosen_graph: str
    confidence: float
    threshold: float
    low_confidence: bool
    escalations: int
    total_cost_usd: float
    total_ms: float
    attempts: tuple[AttemptRecord, ...]
    confidence_result: ConfidenceResult | None
    trace: dict[str, Any]
    budget_exhausted: bool = False
    failed: bool = False
    error: str | None = None


def _synthetic_confidence_result(
    *,
    confidence: float,
    threshold: float,
    answer: str,
) -> ConfidenceResult:
    """Fallback ConfidenceResult when an external custom GraphExecutor is injected."""
    accepted = bool(answer.strip()) and confidence >= threshold
    signals = ConfidenceSignals(
        sample_agreement=None,
        sample_agreement_method="custom_executor",
        math_recompute_score=None,
        math_matched=None,
        grounding_score=None,
        retrieval_top_score=None,
        verifier_score=None,
        verifier_verdict=None,
        calc_ok=None,
        is_risky=False,
        unsupported_claims=(),
        available_evidence=(),
        missing_evidence=("sample_agreement", "math_recompute", "grounding", "verifier"),
    )
    return ConfidenceResult(
        confidence=round(confidence, 4),
        threshold=threshold,
        accepted=accepted,
        used_fallback_weights=True,
        signals=signals,
        evidence_details={},
        sample_call_cost_usd=0.0,
        sample_call_ms=0.0,
        reason="Confidence computed by external executor.",
    )


class NeuroRoutePipeline:
    """End-to-end NeuroRoute orchestrator with signal extraction, routing, execution, and escalation."""

    def __init__(
        self,
        config: AppConfig,
        client: LLMClient,
        *,
        retriever: Retriever | None = None,
        tracker: Tracker | None = None,
        embedder: Embedder | None = None,
        extractor: SignalExtractor | None = None,
        router: QueryRouter | None = None,
        planner: GraphPlanner | None = None,
        executor: GraphExecutor | None = None,
        confidence_estimator: ConfidenceEstimator | None = None,
        risk_gate: RiskGate | None = None,
        max_workers: int = 4,
    ) -> None:
        self._config = config
        self._client = client
        self._retriever = retriever
        self._tracker = tracker
        self._risk_gate = risk_gate or RiskGate(threshold=config.thresholds.risk_threshold)

        self._extractor = extractor or SignalExtractor(
            config,
            embedder=embedder,
            risk_gate=self._risk_gate,
            retriever=retriever,
        )
        self._router = router or QueryRouter(
            config,
            self._extractor,
            client=client,
            tracker=tracker,
        )
        tracker_stats = tracker.get_model_stats() if tracker is not None else None
        self._planner = planner or GraphPlanner(config, tracker_stats=tracker_stats)
        self._confidence = confidence_estimator or ConfidenceEstimator(
            config,
            embedder=embedder,
        )

        self._captured_confidence: dict[str, ConfidenceResult] = {}
        self._capture_lock = threading.Lock()
        self._id_lock = threading.Lock()
        self._query_counter = 0

        if executor is not None:
            self._executor = executor
            self._uses_internal_executor = False
        else:
            base_conf_fn = self._confidence.as_executor_fn(client=client, tracker=tracker)

            def _capturing_conf_fn(state: ExecutionState) -> float:
                score = float(base_conf_fn(state))
                res = state.extra_signals.get("confidence_result")
                if isinstance(res, ConfidenceResult):
                    with self._capture_lock:
                        self._captured_confidence[state.query_id] = res
                return score

            self._executor = GraphExecutor(
                config,
                client,
                retriever=retriever,
                tracker=tracker,
                risk_gate=self._risk_gate,
                confidence_fn=_capturing_conf_fn,
                max_workers=max_workers,
            )
            self._uses_internal_executor = True

    @property
    def router(self) -> QueryRouter:
        return self._router

    @property
    def planner(self) -> GraphPlanner:
        return self._planner

    @property
    def confidence_estimator(self) -> ConfidenceEstimator:
        return self._confidence

    def _next_query_id(self) -> str:
        with self._id_lock:
            self._query_counter += 1
            return f"q_{self._query_counter:04d}_{uuid.uuid4().hex[:6]}"

    def _log_step_errors(self, query_id: str, steps: tuple[dict[str, Any], ...]) -> None:
        if self._tracker is None:
            return
        for step in steps:
            if step.get("name") == "generate" and step.get("status") == "error":
                model_key = str(step.get("model") or "small")
                spec = self._config.models.get(model_key)
                model_name = spec.name if spec is not None else f"unknown-{model_key}"
                provider = spec.provider if spec is not None else getattr(self._client, "provider", "unknown")
                self._tracker.log_error_call(
                    provider=provider,
                    model_key=model_key,
                    model=model_name,
                    error=str(step.get("error") or "Generation failed"),
                    query_id=query_id,
                    latency_ms=float(step.get("ms") or 0.0),
                )

    def run(
        self,
        query: str,
        *,
        query_id: str | None = None,
        budget: BudgetConfig | None = None,
        max_escalations: int | None = None,
        retrieval_similarity: float | None = None,
    ) -> PipelineResult:
        """Execute end-to-end routing, planning, execution, confidence scoring, and escalation."""
        qid = query_id or self._next_query_id()
        active_budget = budget if budget is not None else self._config.budget
        esc_limit = (
            self._config.thresholds.max_escalations
            if max_escalations is None
            else max(0, int(max_escalations))
        )

        if self._tracker is not None:
            self._planner.update_tracker_stats(self._tracker.get_model_stats())

        signals: QuerySignals = self._extractor.extract(
            query,
            retrieval_similarity=retrieval_similarity,
        )
        route: RouteDecision = self._router.route(
            query,
            signals=signals,
            retrieval_similarity=retrieval_similarity,
            query_id=qid,
        )

        try:
            pathway: PlannedPathway = self._planner.plan(route.query_type, budget=active_budget)
        except BudgetExceededError as exc:
            rejected = [r.to_trace_dict() for r in exc.rejected]
            steps = [
                {
                    "name": "plan",
                    "attempt": 0,
                    "status": "budget_exceeded",
                    "query_type": route.query_type,
                    "error": str(exc),
                }
            ]
            total_cost = round(route.fallback_cost_usd, 8)
            total_ms = round(route.router_ms, 3)
            trace = build_trace(
                query_id=qid,
                signals=signals.to_trace_dict(),
                router=route.to_trace_dict(),
                steps=steps,
                final={
                    "confidence": 0.0,
                    "threshold": round(self._confidence.threshold, 4),
                    "total_cost": total_cost,
                    "total_ms": total_ms,
                    "escalations": 0,
                    "low_confidence": True,
                    "budget_exhausted": True,
                    "failed": True,
                    "error": str(exc),
                },
                query_type=route.query_type,
                chosen_graph="none",
                rejected_graphs=rejected,
            )
            trace["attempts"] = []
            if self._tracker is not None:
                self._tracker.log_query(trace, query_text=query, outcome="budget_exceeded")
            return PipelineResult(
                query_id=qid,
                answer="",
                route=route,
                query_type=route.query_type,
                chosen_graph="none",
                confidence=0.0,
                threshold=round(self._confidence.threshold, 4),
                low_confidence=True,
                escalations=0,
                total_cost_usd=total_cost,
                total_ms=total_ms,
                attempts=(),
                confidence_result=None,
                trace=trace,
                budget_exhausted=True,
                failed=True,
                error=str(exc),
            )

        attempts: list[AttemptRecord] = []
        attempted_templates: list[str] = []
        all_steps: list[dict[str, Any]] = []
        all_rejected: list[dict[str, Any]] = []

        escalations = 0
        cumulative_exec_cost = 0.0
        cumulative_exec_ms = 0.0
        budget_exhausted = False
        low_confidence = False

        while True:
            attempt_idx = len(attempts)
            all_steps.append(
                {
                    "name": "plan",
                    "attempt": attempt_idx,
                    "template_id": pathway.template_id,
                    "tier": pathway.selected.template.tier,
                    "estimated_cost_usd": pathway.selected.estimated_cost_usd,
                    "estimated_latency_ms": pathway.selected.estimated_latency_ms,
                    "expected_accuracy": pathway.selected.expected_accuracy,
                    "status": "ok",
                }
            )
            rejected_dicts = tuple(r.to_trace_dict() for r in pathway.rejected)
            all_rejected.extend(rejected_dicts)

            # Clear any stale entry before executing the pathway.
            with self._capture_lock:
                self._captured_confidence.pop(qid, None)

            exec_result = self._executor.execute(
                query,
                pathway,
                query_id=qid,
                signals=signals,
                route_decision=None,
                escalations=escalations,
            )
            with self._capture_lock:
                conf_result = self._captured_confidence.pop(qid, None)

            if conf_result is None:
                conf_result = _synthetic_confidence_result(
                    confidence=exec_result.confidence,
                    threshold=self._confidence.threshold,
                    answer=exec_result.answer,
                )

            self._log_step_errors(qid, exec_result.steps)

            # Include simulated sample call latency when MockClient doesn't sleep wall-clock time.
            conf_step_ms = max(
                (float(s.get("ms") or 0.0) for s in exec_result.steps if s.get("name") == "confidence"),
                default=0.0,
            )
            extra_sample_ms = max(0.0, conf_result.sample_call_ms - conf_step_ms)
            attempt_ms = round(exec_result.total_ms + extra_sample_ms, 3)

            gen_errors = [
                str(s.get("error") or "Generation failed")
                for s in exec_result.steps
                if s.get("name") == "generate" and s.get("status") == "error"
            ]
            attempt_error = "; ".join(gen_errors) if (gen_errors and not exec_result.answer.strip()) else None

            tagged_steps = tuple({**step, "attempt": attempt_idx} for step in exec_result.steps)
            all_steps.extend(tagged_steps)
            all_steps.append(
                {
                    "name": "confidence_details",
                    "attempt": attempt_idx,
                    **conf_result.to_trace_dict(),
                }
            )

            attempt_record = AttemptRecord(
                attempt_index=attempt_idx,
                template_id=pathway.template_id,
                tier=pathway.selected.template.tier,
                answer=exec_result.answer,
                confidence=conf_result.confidence,
                accepted=conf_result.accepted and bool(exec_result.answer.strip()),
                cost_usd=exec_result.total_cost_usd,
                latency_ms=attempt_ms,
                confidence_result=conf_result,
                steps=tagged_steps,
                parallel_waves=exec_result.parallel_waves,
                rejected_graphs=rejected_dicts,
                error=attempt_error,
            )
            attempts.append(attempt_record)
            attempted_templates.append(pathway.template_id)

            cumulative_exec_cost += exec_result.total_cost_usd
            cumulative_exec_ms += attempt_ms

            if attempt_record.accepted:
                low_confidence = False
                break

            if escalations >= esc_limit:
                low_confidence = True
                all_steps.append(
                    {
                        "name": "escalation_stopped",
                        "attempt": attempt_idx,
                        "reason": "max_escalations_reached",
                        "escalations": escalations,
                        "max_escalations": esc_limit,
                    }
                )
                break

            spent_cost = route.fallback_cost_usd + cumulative_exec_cost
            spent_ms = route.router_ms + cumulative_exec_ms
            rem_cost = (
                None
                if active_budget.max_cost_usd is None
                else max(0.0, active_budget.max_cost_usd - spent_cost)
            )
            rem_latency = (
                None
                if active_budget.max_latency_ms is None
                else max(0, int(active_budget.max_latency_ms - spent_ms))
            )
            remaining_budget = BudgetConfig(max_cost_usd=rem_cost, max_latency_ms=rem_latency)

            try:
                next_pathway = self._planner.plan_escalation(
                    route.query_type,
                    pathway,
                    budget=remaining_budget,
                    exclude_templates=attempted_templates,
                )
            except BudgetExceededError as exc:
                budget_exhausted = True
                low_confidence = True
                all_rejected.extend(r.to_trace_dict() for r in exc.rejected)
                all_steps.append(
                    {
                        "name": "escalation_blocked",
                        "attempt": attempt_idx,
                        "reason": "budget_exceeded",
                        "remaining_cost_usd": rem_cost,
                        "remaining_latency_ms": rem_latency,
                        "error": str(exc),
                    }
                )
                break

            if next_pathway is None:
                low_confidence = True
                all_steps.append(
                    {
                        "name": "escalation_stopped",
                        "attempt": attempt_idx,
                        "reason": "no_stronger_template",
                        "current_template": pathway.template_id,
                    }
                )
                break

            escalations += 1
            all_steps.append(
                {
                    "name": "escalate",
                    "escalation_number": escalations,
                    "from_template": pathway.template_id,
                    "to_template": next_pathway.template_id,
                    "from_tier": pathway.selected.template.tier,
                    "to_tier": next_pathway.selected.template.tier,
                    "confidence": round(conf_result.confidence, 4),
                    "threshold": round(conf_result.threshold, 4),
                    "reason": conf_result.reason,
                }
            )
            pathway = next_pathway

        final_attempt = attempts[-1]
        best_non_empty = next(
            (a for a in reversed(attempts) if a.answer.strip()),
            final_attempt,
        )
        final_answer = best_non_empty.answer
        failed = not bool(final_answer.strip())
        final_error = best_non_empty.error if failed else None

        total_cost = round(route.fallback_cost_usd + cumulative_exec_cost, 8)
        total_ms = round(route.router_ms + cumulative_exec_ms, 3)

        if failed:
            outcome = "failed"
        elif budget_exhausted:
            outcome = "budget_exhausted"
        elif low_confidence:
            outcome = "low_confidence"
        else:
            outcome = "completed"

        final_block: dict[str, Any] = {
            "confidence": round(final_attempt.confidence, 4),
            "threshold": round(final_attempt.confidence_result.threshold, 4),
            "total_cost": total_cost,
            "total_ms": total_ms,
            "escalations": escalations,
            "low_confidence": low_confidence,
            "budget_exhausted": budget_exhausted,
            "failed": failed,
            "unsupported_claims": list(final_attempt.confidence_result.signals.unsupported_claims),
            "parallel_waves": [list(w) for w in final_attempt.parallel_waves],
        }
        if final_error is not None:
            final_block["error"] = final_error

        trace = build_trace(
            query_id=qid,
            signals=signals.to_trace_dict(),
            router=route.to_trace_dict(),
            steps=all_steps,
            final=final_block,
            query_type=route.query_type,
            chosen_graph=final_attempt.template_id,
            rejected_graphs=all_rejected,
        )
        trace["attempts"] = [a.to_trace_dict() for a in attempts]

        if self._tracker is not None:
            self._tracker.log_query(trace, query_text=query, outcome=outcome)

        return PipelineResult(
            query_id=qid,
            answer=final_answer,
            route=route,
            query_type=route.query_type,
            chosen_graph=final_attempt.template_id,
            confidence=round(final_attempt.confidence, 4),
            threshold=round(final_attempt.confidence_result.threshold, 4),
            low_confidence=low_confidence,
            escalations=escalations,
            total_cost_usd=total_cost,
            total_ms=total_ms,
            attempts=tuple(attempts),
            confidence_result=final_attempt.confidence_result,
            trace=trace,
            budget_exhausted=budget_exhausted,
            failed=failed,
            error=final_error,
        )
