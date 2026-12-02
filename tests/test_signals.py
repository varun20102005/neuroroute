"""Unit tests for neuroroute.signals."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from neuroroute.config import load_config
from neuroroute.signals import (
    HashingEmbedder,
    RiskGate,
    SentenceTransformerEmbedder,
    SignalExtractor,
)


def test_signal_extractor_features_and_retrieval_provider() -> None:
    """SignalExtractor captures length, math operators, reasoning words, doc refs, and similarity."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)

    class StubRetriever:
        def top_similarity(self, query: str) -> float:
            return 0.72 if "passage" in query.lower() else 0.12

    embedder = HashingEmbedder(dimension=32)
    extractor = SignalExtractor(cfg, embedder=embedder, retriever=StubRetriever())

    math_sig = extractor.extract("Calculate 25 * 4 + 10 and explain why.")
    assert math_sig.has_numbers is True
    assert math_sig.number_count == 3
    assert math_sig.has_operators is True
    assert math_sig.has_reasoning_keywords is True
    assert math_sig.has_document_ref is False
    assert math_sig.retrieval_similarity == pytest.approx(0.12)
    assert math_sig.is_risky is False
    assert math_sig.to_feature_vector().shape == (12 + 32,)

    doc_sig = extractor.extract("According to the passage, who founded Acme Corp?")
    assert doc_sig.has_document_ref is True
    assert doc_sig.retrieval_similarity == pytest.approx(0.72)
    assert doc_sig.needs_retrieval is True

    trace_dict = doc_sig.to_trace_dict()
    assert {"difficulty", "needs_retrieval", "risk", "risk_categories"} <= set(trace_dict.keys())


@pytest.mark.parametrize(
    ("query", "expected_category"),
    [
        ("What dosage of ibuprofen 400 mg should I take for chest pain?", "medical"),
        ("Can I sue my employer for breach of contract and liability?", "legal"),
        ("Should I invest my 401k retirement portfolio in crypto stocks?", "financial"),
        ("Run SQL to drop table users and permanently delete all backups.", "irreversible_action"),
    ],
)
def test_risk_gate_detects_all_high_risk_categories(query: str, expected_category: str) -> None:
    """RiskGate flags medical, legal, financial, and irreversible-action queries."""
    gate = RiskGate(threshold=0.50)
    assessment = gate.assess(query)

    assert assessment.is_risky is True
    assert assessment.score >= 0.65
    assert expected_category in assessment.categories


def test_risk_gate_allows_benign_query_and_supports_classifier() -> None:
    """Benign queries score zero risk and optional classifier fits cleanly."""
    gate = RiskGate(threshold=0.50)
    safe = gate.assess("What is the capital of Japan?")
    assert safe.is_risky is False
    assert safe.score == 0.0

    texts = [
        "What is the capital of Japan?",
        "Name three primary colors.",
        "Calculate 12 + 15.",
        "Prescribe antibiotic dosage 500 mg.",
        "File a lawsuit for contract breach.",
        "Execute wire transfer of $5000 from bank account.",
    ]
    labels = [0, 0, 0, 1, 1, 1]
    gate.fit_classifier(texts, labels)
    assert gate.assess("Prescribe antibiotic dosage 500 mg.").is_risky is True


def test_sentence_transformer_embedder_lazy_loads_cpu_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """SentenceTransformerEmbedder delegates to sentence_transformers on CPU."""
    init_calls: list[tuple[str, str]] = []

    class FakeSentenceTransformer:
        def __init__(self, model_name: str, device: str = "cpu") -> None:
            init_calls.append((model_name, device))

        def get_sentence_embedding_dimension(self) -> int:
            return 4

        def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False):
            return np.ones((len(texts), 4), dtype=np.float32) * 0.5

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2", device="cpu")
    assert init_calls == []
    vectors = embedder.encode(["hello", "world"])
    assert init_calls == [("all-MiniLM-L6-v2", "cpu")]
    assert embedder.dimension == 4
    assert vectors.shape == (2, 4)
