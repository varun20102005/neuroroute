"""Unit tests for neuroroute.executor (DAG execution, concurrency, and trace output)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from neuroroute.clients import MockClient
from neuroroute.config import BudgetConfig, load_config
from neuroroute.executor import GraphExecutor
from neuroroute.graph import DEFAULT_NODE_SPECS, GraphNode, GraphPlanner, PathwayEstimate, PathwayTemplate, PlannedPathway
from neuroroute.retrieval import Retriever
from neuroroute.signals import HashingEmbedder
from neuroroute.tracker import Tracker


def test_executor_runs_math_pathway_with_parallel_wave_and_trace(tmp_path: Path) -> None:
    """Executor runs math_calc_verified, executes calc+verify in same wave, and logs trace."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    client = MockClient(cfg, canned_responses={"Question: What is 6 * 7?": "42"})
    tracker = Tracker(cfg, db_path=tmp_path / "exec.db")
    planner = GraphPlanner(cfg)
    executor = GraphExecutor(cfg, client, tracker=tracker)

    pathway = planner.plan("math", budget=BudgetConfig(max_cost_usd=0.01, max_latency_ms=5000))
    assert pathway.template_id == "math_calc_verified"

    res = executor.execute("What is 6 * 7?", pathway, query_id="q_math_1")

    assert res.answer == "42"
    assert res.chosen_graph == "math_calc_verified"
    assert any(set(wave) == {"calc", "verify"} for wave in res.parallel_waves)
    assert res.trace["query_id"] == "q_math_1"
    assert res.trace["chosen_graph"] == "math_calc_verified"
    assert "rejected_graphs" in res.trace
    assert tracker.get_query_trace("q_math_1") is not None
    tracker.close()


def test_executor_runs_independent_nodes_concurrently() -> None:
    """Independent nodes in the same wave execute concurrently in wall-clock time."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    executor = GraphExecutor(cfg, MockClient(cfg), max_workers=2)

    n1 = GraphNode("branch_a", DEFAULT_NODE_SPECS["retriever"])
    n2 = GraphNode("branch_b", DEFAULT_NODE_SPECS["risk_gate"])
    n3 = GraphNode("join", DEFAULT_NODE_SPECS["confidence_check"], depends_on=("branch_a", "branch_b"))
    tmpl = PathwayTemplate("parallel_test", "easy_factual", 0, "Parallel test", (n1, n2, n3))
    planned = PlannedPathway("easy_factual", PathwayEstimate(tmpl, 0.0, 100.0, 0.9, True, tmpl.nodes))

    thread_names: list[str] = []
    lock = threading.Lock()

    def slow_runner(node: GraphNode, state, state_lock, wave_idx: int):
        if node.node_id in {"branch_a", "branch_b"}:
            time.sleep(0.08)
            with lock:
                thread_names.append(threading.current_thread().name)
        return {"name": node.node_type, "node_id": node.node_id, "ms": 80.0, "cost": 0.0, "wave": wave_idx}

    t0 = time.perf_counter()
    res = executor.execute("test", planned, node_runner=slow_runner)
    elapsed = time.perf_counter() - t0

    assert res.parallel_waves == (("branch_a", "branch_b"), ("join",))
    assert len(set(thread_names)) == 2
    assert elapsed < 0.14


def test_executor_conditional_large_model_skips_or_runs_and_rag_checks_grounding() -> None:
    """Conditional llm_large skips on high verifier score and runs when verifier flags low score."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    planner = GraphPlanner(cfg)
    pathway = planner.plan("complex_reasoning")

    # Case 1: MockClient verifier returns supported (0.91 >= 0.78) -> answer_large skipped
    exec_high = GraphExecutor(cfg, MockClient(cfg))
    res_high = exec_high.execute("Compare Paxos and Raft consensus protocols.", pathway, query_id="q_skip")
    large_steps_high = [s for s in res_high.steps if s["node_id"] == "answer_large"]
    assert large_steps_high[0]["status"] == "skipped"

    # Case 2: Verifier returns unsupported -> answer_large executes
    def low_verifier_fn(prompt: str, model_key: str, temperature: float, max_tokens: int) -> str:
        if model_key == "verifier":
            return json.dumps({"verdict": "unsupported", "score": 0.25, "reason": "Incomplete proof"})
        return f"Answer from {model_key}"

    exec_low = GraphExecutor(cfg, MockClient(cfg, response_fn=low_verifier_fn))
    res_low = exec_low.execute("Compare Paxos and Raft consensus protocols.", pathway, query_id="q_run")
    large_steps_low = [s for s in res_low.steps if s["node_id"] == "answer_large"]
    assert large_steps_low[0]["status"] == "ok"
    assert res_low.answer == "Answer from large"

    # Case 3: Document RAG with grounding check
    retriever = Retriever(embedder=HashingEmbedder(128))
    retriever.add_passages([{"doc_id": "p1", "context": "CRISPR uses the Cas9 enzyme to edit DNA."}])
    rag_plan = planner.plan("document_question")
    rag_client = MockClient(
        cfg,
        response_fn=lambda *_: "CRISPR uses the Cas9 enzyme. It also uses 999 lasers.",
    )
    rag_exec = GraphExecutor(cfg, rag_client, retriever=retriever)
    rag_res = rag_exec.execute("What enzyme does CRISPR use?", rag_plan, query_id="q_rag")
    assert len(rag_res.unsupported_claims) == 1
    assert "999 lasers" in rag_res.unsupported_claims[0]
