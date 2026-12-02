"""Execution graph runner with concurrent execution for independent nodes."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from neuroroute.clients.base import ClientError, GenerationResult, LLMClient
from neuroroute.config import AppConfig
from neuroroute.graph import GraphNode, PlannedPathway
from neuroroute.retrieval import RetrievedChunk, Retriever
from neuroroute.router import RouteDecision
from neuroroute.signals import QuerySignals, RiskAssessment, RiskGate
from neuroroute.tools import (
    CalculatorResult,
    GroundingResult,
    MathRecomputeResult,
    VerifierResult,
    check_grounding,
    extract_arithmetic_expression,
    math_recompute_check,
    safe_calculate,
    verify_with_llm,
)
from neuroroute.tracker import Tracker, build_trace, compute_cost


@dataclass
class ExecutionState:
    """Mutable shared state passed through nodes of an execution graph."""

    query_id: str
    query: str
    answer: str = ""
    prior_answer: str = ""
    passages: list[RetrievedChunk] = field(default_factory=list)
    retrieval_scores: list[float] = field(default_factory=list)
    calc_result: CalculatorResult | None = None
    grounding_result: GroundingResult | None = None
    recompute_result: MathRecomputeResult | None = None
    verifier_result: VerifierResult | None = None
    risk_assessment: RiskAssessment | None = None
    sample_agreement: float | None = None
    confidence: float = 0.5
    total_cost_usd: float = 0.0
    steps: list[dict[str, Any]] = field(default_factory=list)
    parallel_waves: list[list[str]] = field(default_factory=list)
    extra_signals: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionResult:
    """Result and TRD section 5 trace produced by running a PlannedPathway."""

    query_id: str
    answer: str
    chosen_graph: str
    query_type: str
    confidence: float
    total_cost_usd: float
    total_ms: float
    low_confidence: bool
    parallel_waves: tuple[tuple[str, ...], ...]
    steps: tuple[dict[str, Any], ...]
    unsupported_claims: tuple[str, ...]
    trace: dict[str, Any]


ConfidenceFn = Callable[[ExecutionState], float]


def default_evidence_confidence(state: ExecutionState) -> float:
    """Heuristic fallback confidence combiner before Prompt 5 calibration is fitted."""
    signals: list[float] = []
    if state.recompute_result is not None:
        signals.append(state.recompute_result.score)
    if state.grounding_result is not None:
        signals.append(state.grounding_result.score)
    if state.verifier_result is not None:
        signals.append(state.verifier_result.score)
    if state.sample_agreement is not None:
        signals.append(state.sample_agreement)
    if state.calc_result is not None and state.recompute_result is None:
        signals.append(0.85 if state.calc_result.ok else 0.25)

    if not signals:
        base = 0.80 if state.answer.strip() else 0.15
    else:
        base = sum(signals) / len(signals)

    if state.risk_assessment is not None and state.risk_assessment.is_risky:
        if state.verifier_result is None or state.verifier_result.verdict != "supported":
            base = min(base, 0.55)
    return round(max(0.0, min(1.0, base)), 4)


def _format_generation_prompt(query: str, passages: Sequence[RetrievedChunk], prior_answer: str = "") -> str:
    parts: list[str] = []
    if passages:
        context_lines = "\n".join(f"[{idx + 1}] {p.text}" for idx, p in enumerate(passages[:3]))
        parts.append(f"Use the following passages to answer accurately:\n{context_lines}")
    if prior_answer:
        parts.append(f"A previous draft answer was flagged for review:\n{prior_answer}")
    parts.append(f"Question: {query}")
    return "\n\n".join(parts)


class GraphExecutor:
    """Executes a PlannedPathway DAG, running independent nodes concurrently."""

    def __init__(
        self,
        config: AppConfig,
        client: LLMClient,
        *,
        retriever: Retriever | None = None,
        tracker: Tracker | None = None,
        risk_gate: RiskGate | None = None,
        confidence_fn: ConfidenceFn | None = None,
        max_workers: int = 4,
    ) -> None:
        self._config = config
        self._client = client
        self._retriever = retriever
        self._tracker = tracker
        self._risk_gate = risk_gate or RiskGate(threshold=config.thresholds.risk_threshold)
        self._confidence_fn = confidence_fn or default_evidence_confidence
        self._max_workers = max(1, max_workers)

    def _record_llm_call(self, result: GenerationResult, query_id: str) -> float:
        if self._tracker is not None:
            record = self._tracker.log_call(result, query_id=query_id)
            return record.cost_usd
        return compute_cost(
            result.tokens_in,
            result.tokens_out,
            self._config.get_price(result.model),
        )

    def _should_run_node(self, node: GraphNode, state: ExecutionState) -> bool:
        if node.condition is None:
            return True
        if node.condition == "low_confidence":
            verifier = state.verifier_result
            if verifier is None:
                return state.confidence < self._config.thresholds.acceptance_confidence
            return (
                verifier.verdict != "supported"
                or verifier.score < self._config.thresholds.acceptance_confidence
            )
        return True

    def _run_single_node(
        self,
        node: GraphNode,
        state: ExecutionState,
        state_lock: threading.Lock,
        wave_index: int,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        with state_lock:
            should_run = self._should_run_node(node, state)
        if not should_run:
            return {
                "name": node.node_type,
                "node_id": node.node_id,
                "status": "skipped",
                "reason": f"condition '{node.condition}' not triggered",
                "ms": 0.0,
                "cost": 0.0,
                "wave": wave_index,
            }

        ntype = node.node_type
        if ntype in {"llm_small", "llm_mid", "llm_large"}:
            model_key = node.spec.model_key or "small"
            with state_lock:
                passages = list(state.passages)
                prior = state.prior_answer if ntype == "llm_large" else ""
                query = state.query
            prompt = _format_generation_prompt(query, passages, prior_answer=prior)
            try:
                gen = self._client.generate(prompt, model_key=model_key, temperature=0.0, max_tokens=512)
                cost = self._record_llm_call(gen, state.query_id)
                with state_lock:
                    if state.answer:
                        state.prior_answer = state.answer
                    state.answer = gen.text
                    state.total_cost_usd += cost
                elapsed = max((time.perf_counter() - t0) * 1000.0, gen.latency_ms)
                return {
                    "name": "generate",
                    "node_id": node.node_id,
                    "node_type": ntype,
                    "model": model_key,
                    "tokens_in": gen.tokens_in,
                    "tokens_out": gen.tokens_out,
                    "ms": round(elapsed, 3),
                    "cost": round(cost, 8),
                    "status": "ok",
                    "wave": wave_index,
                }
            except ClientError as exc:
                return {
                    "name": "generate",
                    "node_id": node.node_id,
                    "node_type": ntype,
                    "model": model_key,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "cost": 0.0,
                    "status": "error",
                    "error": str(exc),
                    "wave": wave_index,
                }

        if ntype == "retriever":
            with state_lock:
                query = state.query
            hits = self._retriever.search(query, top_k=3) if self._retriever is not None else []
            with state_lock:
                state.passages = list(hits)
                state.retrieval_scores = [h.score for h in hits]
            return {
                "name": "retriever",
                "node_id": node.node_id,
                "hits": len(hits),
                "top_score": round(hits[0].score, 4) if hits else 0.0,
                "ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "cost": 0.0,
                "status": "ok",
                "wave": wave_index,
            }

        if ntype == "calculator_tool":
            with state_lock:
                query = state.query
                answer = state.answer
            expr = extract_arithmetic_expression(query) or extract_arithmetic_expression(answer) or ""
            calc_res = safe_calculate(expr)
            with state_lock:
                state.calc_result = calc_res
            return {
                "name": "calculator_tool",
                "node_id": node.node_id,
                "expression": calc_res.expression,
                "value": calc_res.value,
                "ok": calc_res.ok,
                "error": calc_res.error,
                "ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "cost": 0.0,
                "status": "ok" if calc_res.ok else "failed",
                "wave": wave_index,
            }

        if ntype == "math_recompute_check":
            with state_lock:
                query = state.query
                answer = state.answer
                expr = state.calc_result.expression if state.calc_result and state.calc_result.ok else None
            recomp = math_recompute_check(query, answer, expression=expr, client=self._client)
            cost = 0.0
            extra_ms = 0.0
            if recomp.llm_call is not None:
                cost = self._record_llm_call(recomp.llm_call, state.query_id)
                extra_ms = recomp.llm_call.latency_ms
            with state_lock:
                state.recompute_result = recomp
                state.total_cost_usd += cost
            return {
                "name": "math_recompute_check",
                "node_id": node.node_id,
                "expression": recomp.expression,
                "computed_value": recomp.computed_value,
                "answer_value": recomp.answer_value,
                "matched": recomp.matched,
                "score": recomp.score,
                "reason": recomp.reason,
                "ms": round(max((time.perf_counter() - t0) * 1000.0, extra_ms), 3),
                "cost": round(cost, 8),
                "status": "ok" if recomp.ok else "failed",
                "wave": wave_index,
            }

        if ntype == "grounding_check":
            with state_lock:
                answer = state.answer
                passages = list(state.passages)
            grounding = check_grounding(answer, passages)
            with state_lock:
                state.grounding_result = grounding
            return {
                "name": "grounding_check",
                "node_id": node.node_id,
                "grounded": grounding.grounded,
                "score": grounding.score,
                "total_claims": grounding.total_claims,
                "unsupported_claims": list(grounding.unsupported_claims),
                "ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "cost": 0.0,
                "status": "ok",
                "wave": wave_index,
            }

        if ntype == "independent_verifier":
            with state_lock:
                query = state.query
                answer = state.answer
                passages = list(state.passages)
            ver = verify_with_llm(self._client, query, answer, passages=passages, model_key="verifier")
            cost = 0.0
            extra_ms = 0.0
            if ver.llm_call is not None:
                cost = self._record_llm_call(ver.llm_call, state.query_id)
                extra_ms = ver.llm_call.latency_ms
            with state_lock:
                state.verifier_result = ver
                state.total_cost_usd += cost
            return {
                "name": "verify",
                "node_id": node.node_id,
                "model": "verifier",
                "verdict": ver.verdict,
                "score": ver.score,
                "reason": ver.reason,
                "ms": round(max((time.perf_counter() - t0) * 1000.0, extra_ms), 3),
                "cost": round(cost, 8),
                "status": "ok",
                "wave": wave_index,
            }

        if ntype == "risk_gate":
            with state_lock:
                query = state.query
            assessment = self._risk_gate.assess(query)
            with state_lock:
                state.risk_assessment = assessment
            return {
                "name": "risk_gate",
                "node_id": node.node_id,
                "risk_score": assessment.score,
                "is_risky": assessment.is_risky,
                "categories": list(assessment.categories),
                "ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "cost": 0.0,
                "status": "ok",
                "wave": wave_index,
            }

        if ntype == "confidence_check":
            with state_lock:
                conf = float(self._confidence_fn(state))
                state.confidence = conf
                threshold = self._config.thresholds.acceptance_confidence
                decision = "accept" if conf >= threshold else "escalate"
            return {
                "name": "confidence",
                "node_id": node.node_id,
                "value": round(conf, 4),
                "threshold": threshold,
                "decision": decision,
                "ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "cost": 0.0,
                "status": "ok",
                "wave": wave_index,
            }

        raise ValueError(f"Unsupported node type in graph: {ntype!r}")

    def execute(
        self,
        query: str,
        pathway: PlannedPathway,
        *,
        query_id: str = "q_0001",
        signals: QuerySignals | None = None,
        route_decision: RouteDecision | None = None,
        escalations: int = 0,
        node_runner: Callable[[GraphNode, ExecutionState, threading.Lock, int], dict[str, Any]] | None = None,
    ) -> ExecutionResult:
        """Execute all nodes in pathway respecting DAG dependencies and running ready waves concurrently."""
        start_wall = time.perf_counter()
        state = ExecutionState(query_id=query_id, query=query)
        state_lock = threading.Lock()
        runner = node_runner or self._run_single_node

        node_map = {node.node_id: node for node in pathway.nodes}
        completed: set[str] = set()
        pending = [node.node_id for node in pathway.nodes]
        wave_index = 0
        total_critical_ms = 0.0

        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            while pending:
                ready_ids = [
                    nid
                    for nid in pending
                    if all(dep in completed for dep in node_map[nid].depends_on)
                ]
                if not ready_ids:
                    raise ValueError(f"Cycle or missing dependency in pathway {pathway.template_id!r}.")

                state.parallel_waves.append(list(ready_ids))
                if len(ready_ids) == 1:
                    step = runner(node_map[ready_ids[0]], state, state_lock, wave_index)
                    wave_steps = [step]
                else:
                    futures = [
                        pool.submit(runner, node_map[nid], state, state_lock, wave_index)
                        for nid in ready_ids
                    ]
                    wave_steps = [f.result() for f in futures]

                state.steps.extend(wave_steps)
                wave_ms = max((float(s.get("ms", 0.0)) for s in wave_steps), default=0.0)
                total_critical_ms += wave_ms

                completed.update(ready_ids)
                pending = [nid for nid in pending if nid not in completed]
                wave_index += 1

        wall_ms = (time.perf_counter() - start_wall) * 1000.0
        router_ms = route_decision.router_ms if route_decision is not None else 0.0
        router_cost = route_decision.fallback_cost_usd if route_decision is not None else 0.0
        total_cost = round(state.total_cost_usd + router_cost, 8)
        total_ms = round(max(wall_ms, total_critical_ms) + router_ms, 3)

        unsupported = (
            state.grounding_result.unsupported_claims
            if state.grounding_result is not None
            else ()
        )
        low_confidence = state.confidence < self._config.thresholds.acceptance_confidence

        trace = build_trace(
            query_id=query_id,
            signals=signals.to_trace_dict() if signals is not None else {},
            router=(
                route_decision.to_trace_dict()
                if route_decision is not None
                else {"tier": pathway.query_type, "prob": 1.0, "llm_fallback_used": False, "router_ms": 0.0}
            ),
            steps=state.steps,
            final={
                "confidence": round(state.confidence, 4),
                "total_cost": total_cost,
                "total_ms": total_ms,
                "escalations": escalations,
                "low_confidence": low_confidence,
                "unsupported_claims": list(unsupported),
                "parallel_waves": [list(w) for w in state.parallel_waves],
            },
            query_type=pathway.query_type,
            chosen_graph=pathway.template_id,
            rejected_graphs=[r.to_trace_dict() for r in pathway.rejected],
        )

        if self._tracker is not None:
            self._tracker.log_query(trace, query_text=query)

        return ExecutionResult(
            query_id=query_id,
            answer=state.answer,
            chosen_graph=pathway.template_id,
            query_type=pathway.query_type,
            confidence=round(state.confidence, 4),
            total_cost_usd=total_cost,
            total_ms=total_ms,
            low_confidence=low_confidence,
            parallel_waves=tuple(tuple(w) for w in state.parallel_waves),
            steps=tuple(state.steps),
            unsupported_claims=unsupported,
            trace=trace,
        )
