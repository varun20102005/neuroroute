"""Node library, pathway templates, and budget-aware execution graph planner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from neuroroute.config import AppConfig, BudgetConfig
from neuroroute.router import QUERY_TYPES, normalize_query_type

NODE_LIBRARY_NAMES: tuple[str, ...] = (
    "llm_small",
    "llm_mid",
    "llm_large",
    "retriever",
    "calculator_tool",
    "grounding_check",
    "math_recompute_check",
    "independent_verifier",
    "risk_gate",
    "confidence_check",
)


@dataclass(frozen=True)
class NodeSpec:
    """Declarative specification for a node type in the NeuroRoute node library."""

    node_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    default_cost_usd: float
    default_latency_ms: float
    model_key: str | None = None
    description: str = ""


# Documented prior default costs (USD) and latencies (ms) used until Tracker stats exist.
DEFAULT_NODE_SPECS: dict[str, NodeSpec] = {
    "llm_small": NodeSpec(
        node_type="llm_small",
        inputs=("query", "passages"),
        outputs=("answer",),
        default_cost_usd=0.00004,
        default_latency_ms=220.0,
        model_key="small",
        description="Fast small-model generation.",
    ),
    "llm_mid": NodeSpec(
        node_type="llm_mid",
        inputs=("query", "passages"),
        outputs=("answer",),
        default_cost_usd=0.00045,
        default_latency_ms=520.0,
        model_key="mid",
        description="70B-class mid-tier model generation.",
    ),
    "llm_large": NodeSpec(
        node_type="llm_large",
        inputs=("query", "passages", "prior_answer"),
        outputs=("answer",),
        default_cost_usd=0.00035,
        default_latency_ms=920.0,
        model_key="large",
        description="High-capability large-model generation.",
    ),
    "retriever": NodeSpec(
        node_type="retriever",
        inputs=("query",),
        outputs=("passages", "retrieval_scores"),
        default_cost_usd=0.0,
        default_latency_ms=25.0,
        description="Local vector-store retrieval returning top-k passages.",
    ),
    "calculator_tool": NodeSpec(
        node_type="calculator_tool",
        inputs=("query", "answer"),
        outputs=("calc_expression", "calc_value"),
        default_cost_usd=0.0,
        default_latency_ms=3.0,
        description="AST-restricted safe arithmetic evaluator.",
    ),
    "grounding_check": NodeSpec(
        node_type="grounding_check",
        inputs=("answer", "passages"),
        outputs=("grounding_score", "unsupported_claims"),
        default_cost_usd=0.0,
        default_latency_ms=12.0,
        description="Claim-by-claim passage grounding check.",
    ),
    "math_recompute_check": NodeSpec(
        node_type="math_recompute_check",
        inputs=("query", "answer", "calc_expression"),
        outputs=("recompute_score", "recompute_matched"),
        default_cost_usd=0.00002,
        default_latency_ms=140.0,
        description="Independent expression recomputation and answer comparison.",
    ),
    "independent_verifier": NodeSpec(
        node_type="independent_verifier",
        inputs=("query", "answer", "passages"),
        outputs=("verifier_verdict", "verifier_score"),
        default_cost_usd=0.00028,
        default_latency_ms=650.0,
        model_key="verifier",
        description="Cross-provider verifier returning structured JSON verdict.",
    ),
    "risk_gate": NodeSpec(
        node_type="risk_gate",
        inputs=("query",),
        outputs=("risk_score", "risk_categories", "is_risky"),
        default_cost_usd=0.0,
        default_latency_ms=2.0,
        description="Rule/classifier detector forcing mandatory verification on risky inputs.",
    ),
    "confidence_check": NodeSpec(
        node_type="confidence_check",
        inputs=("query", "answer", "grounding_score", "recompute_score", "verifier_score"),
        outputs=("confidence", "accept"),
        default_cost_usd=0.0,
        default_latency_ms=3.0,
        description="Combines evidence signals into a calibrated correctness probability.",
    ),
}

# Prior expected accuracy per (query_type, template_id) before real benchmark statistics exist.
PRIOR_TEMPLATE_ACCURACY: dict[str, dict[str, float]] = {
    "easy_factual": {
        "simple_factual_fast": 0.90,
        "simple_factual_verified": 0.90,
        "simple_factual_large_verified": 0.95,
    },
    "document_question": {
        "document_rag_light": 0.76,
        "document_rag_mid": 0.88,
        "document_rag_large_verified": 0.95,
    },
    "math": {
        "math_calc_small": 0.78,
        "math_calc_verified": 0.89,
        "math_calc_large_verified": 0.96,
    },
    "complex_reasoning": {
        "complex_reasoning_adaptive": 0.88,
        "simple_factual_verified": 0.74,
        "complex_reasoning_large_verified": 0.95,
    },
    "risky": {
        "risky_mandatory_verify": 0.90,
        "risky_large_verified": 0.96,
    },
}


@dataclass(frozen=True)
class GraphNode:
    """Concrete node instance inside a pathway execution graph."""

    node_id: str
    spec: NodeSpec
    depends_on: tuple[str, ...] = ()
    condition: str | None = None
    estimated_cost_usd: float = 0.0
    estimated_latency_ms: float = 0.0

    @property
    def node_type(self) -> str:
        return self.spec.node_type

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "inputs": list(self.spec.inputs),
            "outputs": list(self.spec.outputs),
            "depends_on": list(self.depends_on),
            "condition": self.condition,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "estimated_latency_ms": round(self.estimated_latency_ms, 2),
        }


@dataclass(frozen=True)
class PathwayTemplate:
    """Reusable directed acyclic graph template for a query category."""

    template_id: str
    query_type: str
    tier: int
    description: str
    nodes: tuple[GraphNode, ...]


def _make_node(
    node_id: str,
    node_type: str,
    *,
    depends_on: tuple[str, ...] = (),
    condition: str | None = None,
) -> GraphNode:
    spec = DEFAULT_NODE_SPECS[node_type]
    return GraphNode(
        node_id=node_id,
        spec=spec,
        depends_on=depends_on,
        condition=condition,
        estimated_cost_usd=spec.default_cost_usd,
        estimated_latency_ms=spec.default_latency_ms,
    )


def build_default_templates() -> dict[str, PathwayTemplate]:
    """Return the 8 pathway templates built from the TRD section 4.0 node library."""
    templates = [
        PathwayTemplate(
            template_id="simple_factual_fast",
            query_type="easy_factual",
            tier=0,
            description="Small model then confidence check.",
            nodes=(
                _make_node("answer_small", "llm_small"),
                _make_node("check_conf", "confidence_check", depends_on=("answer_small",)),
            ),
        ),
        PathwayTemplate(
            template_id="simple_factual_verified",
            query_type="easy_factual",
            tier=1,
            description="Small model, independent verifier, then confidence check.",
            nodes=(
                _make_node("answer_small", "llm_small"),
                _make_node("verify", "independent_verifier", depends_on=("answer_small",)),
                _make_node("check_conf", "confidence_check", depends_on=("verify",)),
            ),
        ),
        PathwayTemplate(
            template_id="document_rag_light",
            query_type="document_question",
            tier=0,
            description="Budget-friendly RAG: retriever, small model, then grounding check.",
            nodes=(
                _make_node("retrieve", "retriever"),
                _make_node("answer_small", "llm_small", depends_on=("retrieve",)),
                _make_node("grounding", "grounding_check", depends_on=("retrieve", "answer_small")),
                _make_node("check_conf", "confidence_check", depends_on=("grounding",)),
            ),
        ),
        PathwayTemplate(
            template_id="document_rag_mid",
            query_type="document_question",
            tier=1,
            description="Retriever, mid model, grounding check, then confidence check.",
            nodes=(
                _make_node("retrieve", "retriever"),
                _make_node("answer_mid", "llm_mid", depends_on=("retrieve",)),
                _make_node("grounding", "grounding_check", depends_on=("retrieve", "answer_mid")),
                _make_node("check_conf", "confidence_check", depends_on=("grounding",)),
            ),
        ),
        PathwayTemplate(
            template_id="math_calc_small",
            query_type="math",
            tier=0,
            description="Small model, safe calculator tool, math recompute check, then confidence check.",
            nodes=(
                _make_node("answer_small", "llm_small"),
                _make_node("calc", "calculator_tool", depends_on=("answer_small",)),
                _make_node("recompute", "math_recompute_check", depends_on=("answer_small", "calc")),
                _make_node("check_conf", "confidence_check", depends_on=("recompute",)),
            ),
        ),
        PathwayTemplate(
            template_id="math_calc_verified",
            query_type="math",
            tier=1,
            description="Mid model, parallel calculator + independent verifier, math recompute check, then confidence check.",
            nodes=(
                _make_node("answer_mid", "llm_mid"),
                _make_node("calc", "calculator_tool", depends_on=("answer_mid",)),
                _make_node("verify", "independent_verifier", depends_on=("answer_mid",)),
                _make_node("recompute", "math_recompute_check", depends_on=("answer_mid", "calc")),
                _make_node("check_conf", "confidence_check", depends_on=("recompute", "verify")),
            ),
        ),
        PathwayTemplate(
            template_id="complex_reasoning_adaptive",
            query_type="complex_reasoning",
            tier=1,
            description="Mid model, independent verifier, conditional large model if confidence is low, then confidence check.",
            nodes=(
                _make_node("answer_mid", "llm_mid"),
                _make_node("verify", "independent_verifier", depends_on=("answer_mid",)),
                _make_node(
                    "answer_large",
                    "llm_large",
                    depends_on=("verify",),
                    condition="low_confidence",
                ),
                _make_node("check_conf", "confidence_check", depends_on=("verify", "answer_large")),
            ),
        ),
        PathwayTemplate(
            template_id="risky_mandatory_verify",
            query_type="risky",
            tier=1,
            description="Risk gate, mid model, mandatory independent verifier, then confidence check.",
            nodes=(
                _make_node("gate", "risk_gate"),
                _make_node("answer_mid", "llm_mid", depends_on=("gate",)),
                _make_node("verify", "independent_verifier", depends_on=("answer_mid",)),
                _make_node("check_conf", "confidence_check", depends_on=("verify",)),
            ),
        ),
    ]
    return {t.template_id: t for t in templates}


def build_escalation_templates() -> dict[str, PathwayTemplate]:
    """Return tier-2 stronger pathway templates used during confidence escalation."""
    escalation_templates = [
        PathwayTemplate(
            template_id="simple_factual_large_verified",
            query_type="easy_factual",
            tier=2,
            description="Large model, independent verifier, then confidence check.",
            nodes=(
                _make_node("answer_large", "llm_large"),
                _make_node("verify", "independent_verifier", depends_on=("answer_large",)),
                _make_node("check_conf", "confidence_check", depends_on=("verify",)),
            ),
        ),
        PathwayTemplate(
            template_id="document_rag_large_verified",
            query_type="document_question",
            tier=2,
            description="Retriever, large model, parallel grounding + verifier, then confidence check.",
            nodes=(
                _make_node("retrieve", "retriever"),
                _make_node("answer_large", "llm_large", depends_on=("retrieve",)),
                _make_node("grounding", "grounding_check", depends_on=("retrieve", "answer_large")),
                _make_node("verify", "independent_verifier", depends_on=("retrieve", "answer_large")),
                _make_node("check_conf", "confidence_check", depends_on=("grounding", "verify")),
            ),
        ),
        PathwayTemplate(
            template_id="math_calc_large_verified",
            query_type="math",
            tier=2,
            description="Large model, parallel calculator + independent verifier, math recompute check, then confidence check.",
            nodes=(
                _make_node("answer_large", "llm_large"),
                _make_node("calc", "calculator_tool", depends_on=("answer_large",)),
                _make_node("verify", "independent_verifier", depends_on=("answer_large",)),
                _make_node("recompute", "math_recompute_check", depends_on=("answer_large", "calc")),
                _make_node("check_conf", "confidence_check", depends_on=("recompute", "verify")),
            ),
        ),
        PathwayTemplate(
            template_id="complex_reasoning_large_verified",
            query_type="complex_reasoning",
            tier=2,
            description="Large model, independent verifier, then confidence check.",
            nodes=(
                _make_node("answer_large", "llm_large"),
                _make_node("verify", "independent_verifier", depends_on=("answer_large",)),
                _make_node("check_conf", "confidence_check", depends_on=("verify",)),
            ),
        ),
        PathwayTemplate(
            template_id="risky_large_verified",
            query_type="risky",
            tier=2,
            description="Risk gate, large model, mandatory independent verifier, then confidence check.",
            nodes=(
                _make_node("gate", "risk_gate"),
                _make_node("answer_large", "llm_large", depends_on=("gate",)),
                _make_node("verify", "independent_verifier", depends_on=("answer_large",)),
                _make_node("check_conf", "confidence_check", depends_on=("verify",)),
            ),
        ),
    ]
    return {t.template_id: t for t in escalation_templates}


@dataclass(frozen=True)
class PathwayEstimate:
    """Estimated cost, critical-path latency, and expected accuracy for a candidate graph."""

    template: PathwayTemplate
    estimated_cost_usd: float
    estimated_latency_ms: float
    expected_accuracy: float
    used_prior_accuracy: bool
    nodes: tuple[GraphNode, ...]


@dataclass(frozen=True)
class RejectedCandidate:
    """A candidate pathway rejected by the planner and the reason why."""

    template_id: str
    estimated_cost_usd: float
    estimated_latency_ms: float
    expected_accuracy: float
    reason: str

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "template_id": self.template_id,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "estimated_latency_ms": round(self.estimated_latency_ms, 2),
            "expected_accuracy": round(self.expected_accuracy, 4),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PlannedPathway:
    """Planner output containing the chosen graph and all rejected candidates."""

    query_type: str
    selected: PathwayEstimate
    rejected: tuple[RejectedCandidate, ...] = field(default_factory=tuple)

    @property
    def template_id(self) -> str:
        return self.selected.template.template_id

    @property
    def nodes(self) -> tuple[GraphNode, ...]:
        return self.selected.nodes

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "query_type": self.query_type,
            "chosen_graph": self.template_id,
            "estimated_cost_usd": round(self.selected.estimated_cost_usd, 6),
            "estimated_latency_ms": round(self.selected.estimated_latency_ms, 2),
            "expected_accuracy": round(self.selected.expected_accuracy, 4),
            "used_prior_accuracy": self.selected.used_prior_accuracy,
            "nodes": [n.to_trace_dict() for n in self.selected.nodes],
            "rejected_graphs": [r.to_trace_dict() for r in self.rejected],
        }


class BudgetExceededError(RuntimeError):
    """Raised when no candidate pathway satisfies the user's budget constraints."""

    def __init__(self, message: str, rejected: Sequence[RejectedCandidate]) -> None:
        super().__init__(message)
        self.rejected = tuple(rejected)


class GraphPlanner:
    """Budget-aware planner selecting among pathway templates per query type."""

    def __init__(
        self,
        config: AppConfig,
        *,
        templates: Mapping[str, PathwayTemplate] | None = None,
        escalation_templates: Mapping[str, PathwayTemplate] | None = None,
        tracker_stats: Mapping[str, Mapping[str, float]] | None = None,
        benchmark_stats: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        self._config = config
        self._templates = dict(templates) if templates is not None else build_default_templates()
        self._escalation_templates = (
            dict(escalation_templates)
            if escalation_templates is not None
            else (build_escalation_templates() if templates is None else {})
        )
        self._tracker_stats = {k: dict(v) for k, v in (tracker_stats or {}).items()}
        self._benchmark_stats = {k: dict(v) for k, v in (benchmark_stats or {}).items()}

    def update_tracker_stats(self, stats: Mapping[str, Mapping[str, float]]) -> None:
        """Refresh observed node cost/latency averages from Tracker.get_model_stats()."""
        self._tracker_stats = {k: dict(v) for k, v in stats.items()}

    def update_benchmark_stats(self, stats: Mapping[str, Mapping[str, float]]) -> None:
        """Refresh expected accuracy per query_type -> template_id from benchmark splits."""
        self._benchmark_stats = {k: dict(v) for k, v in stats.items()}

    def _node_estimates(self, node: GraphNode) -> tuple[float, float]:
        model_key = node.spec.model_key
        if model_key and model_key in self._tracker_stats:
            obs = self._tracker_stats[model_key]
            cost = float(obs.get("avg_cost_usd", node.spec.default_cost_usd))
            latency = float(obs.get("avg_latency_ms", node.spec.default_latency_ms))
            if cost >= 0.0 and latency > 0.0:
                return cost, latency
        return node.spec.default_cost_usd, node.spec.default_latency_ms

    def _estimate_template(self, template: PathwayTemplate, query_type: str) -> PathwayEstimate:
        updated_nodes: list[GraphNode] = []
        finish_times: dict[str, float] = {}
        total_cost = 0.0

        for node in template.nodes:
            cost, latency = self._node_estimates(node)
            # Conditional large model contributes expected partial weight in adaptive graph.
            weight = 0.35 if node.condition == "low_confidence" else 1.0
            total_cost += cost * weight

            start_ms = max((finish_times[dep] for dep in node.depends_on), default=0.0)
            finish_ms = start_ms + latency * weight
            finish_times[node.node_id] = finish_ms
            updated_nodes.append(
                GraphNode(
                    node_id=node.node_id,
                    spec=node.spec,
                    depends_on=node.depends_on,
                    condition=node.condition,
                    estimated_cost_usd=round(cost, 8),
                    estimated_latency_ms=round(latency, 3),
                )
            )

        critical_latency_ms = max(finish_times.values(), default=0.0)
        bench_for_type = self._benchmark_stats.get(query_type, {})
        if template.template_id in bench_for_type:
            expected_acc = float(bench_for_type[template.template_id])
            used_prior = False
        else:
            expected_acc = float(
                PRIOR_TEMPLATE_ACCURACY.get(query_type, {}).get(template.template_id, 0.75)
            )
            used_prior = True

        return PathwayEstimate(
            template=template,
            estimated_cost_usd=round(total_cost, 8),
            estimated_latency_ms=round(critical_latency_ms, 2),
            expected_accuracy=round(expected_acc, 4),
            used_prior_accuracy=used_prior,
            nodes=tuple(updated_nodes),
        )

    def _candidates_for_type(self, query_type: str) -> list[PathwayTemplate]:
        direct = [t for t in self._templates.values() if t.query_type == query_type]
        if query_type == "complex_reasoning" and "simple_factual_verified" in self._templates:
            direct.append(self._templates["simple_factual_verified"])
        if not direct:
            return list(self._templates.values())
        return direct

    def plan(
        self,
        query_type: str,
        *,
        budget: BudgetConfig | None = None,
        min_tier: int = 0,
        exclude_templates: Sequence[str] = (),
        allow_over_budget_fallback: bool = False,
    ) -> PlannedPathway:
        """Select the highest expected-accuracy pathway within budget for query_type."""
        normalized_type = normalize_query_type(query_type)
        if normalized_type not in QUERY_TYPES:
            raise ValueError(f"Unsupported query_type: {query_type!r}")

        active_budget = budget or self._config.budget
        excluded = set(exclude_templates)
        candidates = self._candidates_for_type(normalized_type)

        estimates = [self._estimate_template(tmpl, normalized_type) for tmpl in candidates]
        feasible: list[PathwayEstimate] = []
        rejected: list[RejectedCandidate] = []

        for est in estimates:
            reasons: list[str] = []
            if est.template.template_id in excluded:
                reasons.append("excluded by prior escalation step")
            if est.template.tier < min_tier:
                reasons.append(f"tier {est.template.tier} < min_tier {min_tier}")
            if (
                active_budget.max_cost_usd is not None
                and est.estimated_cost_usd > active_budget.max_cost_usd
            ):
                reasons.append(
                    f"estimated cost ${est.estimated_cost_usd:.6f} > max_cost_usd ${active_budget.max_cost_usd:.6f}"
                )
            if (
                active_budget.max_latency_ms is not None
                and est.estimated_latency_ms > active_budget.max_latency_ms
            ):
                reasons.append(
                    f"estimated latency {est.estimated_latency_ms:.1f}ms > max_latency_ms {active_budget.max_latency_ms}ms"
                )

            if reasons:
                rejected.append(
                    RejectedCandidate(
                        template_id=est.template.template_id,
                        estimated_cost_usd=est.estimated_cost_usd,
                        estimated_latency_ms=est.estimated_latency_ms,
                        expected_accuracy=est.expected_accuracy,
                        reason="; ".join(reasons),
                    )
                )
            else:
                feasible.append(est)

        if not feasible:
            if allow_over_budget_fallback and estimates:
                fallback = min(
                    estimates,
                    key=lambda e: (e.estimated_cost_usd, e.estimated_latency_ms),
                )
                return PlannedPathway(
                    query_type=normalized_type,
                    selected=fallback,
                    rejected=tuple(
                        r for r in rejected if r.template_id != fallback.template.template_id
                    ),
                )
            raise BudgetExceededError(
                f"No pathway template for {normalized_type!r} fits budget "
                f"(max_cost_usd={active_budget.max_cost_usd}, max_latency_ms={active_budget.max_latency_ms}).",
                rejected=rejected,
            )

        # Pick highest expected accuracy, breaking ties by lower cost, then lower latency.
        feasible_sorted = sorted(
            feasible,
            key=lambda e: (-e.expected_accuracy, e.estimated_cost_usd, e.estimated_latency_ms),
        )
        chosen = feasible_sorted[0]
        for runner_up in feasible_sorted[1:]:
            rejected.append(
                RejectedCandidate(
                    template_id=runner_up.template.template_id,
                    estimated_cost_usd=runner_up.estimated_cost_usd,
                    estimated_latency_ms=runner_up.estimated_latency_ms,
                    expected_accuracy=runner_up.expected_accuracy,
                    reason=(
                        f"lower priority than {chosen.template.template_id} "
                        f"(acc={runner_up.expected_accuracy:.2f} vs {chosen.expected_accuracy:.2f}, "
                        f"cost=${runner_up.estimated_cost_usd:.6f} vs ${chosen.estimated_cost_usd:.6f})"
                    ),
                )
            )

        return PlannedPathway(
            query_type=normalized_type,
            selected=chosen,
            rejected=tuple(rejected),
        )

    def plan_escalation(
        self,
        query_type: str,
        current: PlannedPathway,
        *,
        budget: BudgetConfig | None = None,
        exclude_templates: Sequence[str] = (),
    ) -> PlannedPathway | None:
        """Select a genuinely stronger pathway template within budget for escalation."""
        normalized_type = normalize_query_type(query_type)
        active_budget = budget or self._config.budget
        excluded = set(exclude_templates) | {current.template_id}

        combined: dict[str, PathwayTemplate] = dict(self._templates)
        combined.update(self._escalation_templates)
        candidates = [
            t
            for t in combined.values()
            if t.query_type == normalized_type and t.template_id not in excluded
        ]

        current_tier = current.selected.template.tier
        current_acc = current.selected.expected_accuracy

        stronger_candidates = [
            self._estimate_template(t, normalized_type)
            for t in candidates
            if (t.tier > current_tier)
            or (
                t.tier == current_tier
                and self._estimate_template(t, normalized_type).expected_accuracy >= current_acc
            )
        ]

        feasible: list[PathwayEstimate] = []
        rejected: list[RejectedCandidate] = []
        for est in stronger_candidates:
            reasons: list[str] = []
            if (
                active_budget.max_cost_usd is not None
                and est.estimated_cost_usd > active_budget.max_cost_usd
            ):
                reasons.append(
                    f"estimated cost ${est.estimated_cost_usd:.6f} > max_cost_usd ${active_budget.max_cost_usd:.6f}"
                )
            if (
                active_budget.max_latency_ms is not None
                and est.estimated_latency_ms > active_budget.max_latency_ms
            ):
                reasons.append(
                    f"estimated latency {est.estimated_latency_ms:.1f}ms > max_latency_ms {active_budget.max_latency_ms}ms"
                )
            if reasons:
                rejected.append(
                    RejectedCandidate(
                        template_id=est.template.template_id,
                        estimated_cost_usd=est.estimated_cost_usd,
                        estimated_latency_ms=est.estimated_latency_ms,
                        expected_accuracy=est.expected_accuracy,
                        reason="; ".join(reasons),
                    )
                )
            else:
                feasible.append(est)

        if not feasible:
            if rejected:
                raise BudgetExceededError(
                    f"No stronger pathway for {normalized_type!r} fits remaining budget.",
                    rejected=rejected,
                )
            return None

        # Choose the immediate next-stronger tier first (lowest tier > current_tier, then highest expected accuracy).
        feasible.sort(
            key=lambda e: (e.template.tier, -e.expected_accuracy, e.estimated_cost_usd)
        )
        chosen = feasible[0]
        return PlannedPathway(
            query_type=normalized_type,
            selected=chosen,
            rejected=tuple(rejected),
        )
