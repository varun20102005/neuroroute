"""Unit tests for neuroroute.graph (node library, templates, and budget-aware planner)."""

from __future__ import annotations

import pytest

from neuroroute.config import BudgetConfig, load_config
from neuroroute.graph import (
    DEFAULT_NODE_SPECS,
    NODE_LIBRARY_NAMES,
    BudgetExceededError,
    GraphPlanner,
    build_default_templates,
)


def test_node_library_and_templates_match_spec() -> None:
    """All 10 required nodes and 6-8 templates exist with declared IO and estimates."""
    assert set(DEFAULT_NODE_SPECS.keys()) == set(NODE_LIBRARY_NAMES)
    for spec in DEFAULT_NODE_SPECS.values():
        assert len(spec.inputs) >= 1
        assert len(spec.outputs) >= 1
        assert spec.default_cost_usd >= 0.0
        assert spec.default_latency_ms > 0.0

    templates = build_default_templates()
    assert 6 <= len(templates) <= 8


def test_different_query_types_produce_different_graphs() -> None:
    """Planner chooses distinct pathway templates across query types."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    planner = GraphPlanner(cfg)

    chosen = {
        qtype: planner.plan(qtype).template_id
        for qtype in ("easy_factual", "document_question", "math", "complex_reasoning", "risky")
    }

    assert chosen["easy_factual"] == "simple_factual_fast"
    assert chosen["document_question"] == "document_rag_mid"
    assert chosen["math"] == "math_calc_verified"
    assert chosen["complex_reasoning"] == "complex_reasoning_adaptive"
    assert chosen["risky"] == "risky_mandatory_verify"
    assert len(set(chosen.values())) == 5


def test_tight_budget_changes_chosen_graph_and_records_rejections() -> None:
    """Lowering cost or latency budget forces planner to switch to a lighter template."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    planner = GraphPlanner(cfg)

    relaxed = planner.plan("document_question", budget=BudgetConfig(max_cost_usd=0.01, max_latency_ms=5000))
    tight_cost = planner.plan("document_question", budget=BudgetConfig(max_cost_usd=0.0001, max_latency_ms=5000))

    assert relaxed.template_id == "document_rag_mid"
    assert tight_cost.template_id == "document_rag_light"
    assert any(r.template_id == "document_rag_mid" and "max_cost_usd" in r.reason for r in tight_cost.rejected)

    tight_latency = planner.plan("math", budget=BudgetConfig(max_cost_usd=0.01, max_latency_ms=600))
    assert tight_latency.template_id == "math_calc_small"
    assert any(r.template_id == "math_calc_verified" and "max_latency_ms" in r.reason for r in tight_latency.rejected)

    with pytest.raises(BudgetExceededError) as exc_info:
        planner.plan("risky", budget=BudgetConfig(max_cost_usd=0.00001, max_latency_ms=50))
    assert len(exc_info.value.rejected) >= 1


def test_planner_uses_tracker_and_benchmark_stats() -> None:
    """Planner incorporates live Tracker averages and benchmark statistics over priors."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    planner = GraphPlanner(
        cfg,
        tracker_stats={"mid": {"avg_cost_usd": 0.002, "avg_latency_ms": 900.0}},
        benchmark_stats={"document_question": {"document_rag_light": 0.91, "document_rag_mid": 0.85}},
    )

    plan = planner.plan("document_question", budget=BudgetConfig(max_cost_usd=0.01, max_latency_ms=5000))
    assert plan.template_id == "document_rag_light"
    assert plan.selected.used_prior_accuracy is False
    assert plan.selected.expected_accuracy == pytest.approx(0.91)
