"""Unit tests for neuroroute.retrieval and eval.build_retrieval_index."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.build_retrieval_index import build_squad_index
from neuroroute.config import load_config
from neuroroute.retrieval import Retriever, chunk_text, load_and_chunk_folder
from neuroroute.signals import HashingEmbedder, SignalExtractor


def test_chunk_text_overlap_and_validation() -> None:
    """chunk_text splits words with exact overlap and validates arguments."""
    text = " ".join(f"w{i}" for i in range(10))
    chunks = chunk_text(text, doc_id="doc1", chunk_size=4, overlap=2)

    assert [c.text for c in chunks] == [
        "w0 w1 w2 w3",
        "w2 w3 w4 w5",
        "w4 w5 w6 w7",
        "w6 w7 w8 w9",
    ]
    assert chunks[0].chunk_id == "doc1::chunk_0"
    assert chunks[1].start_word == 2
    assert chunks[1].end_word == 6

    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text(text, doc_id="doc1", chunk_size=0, overlap=0)
    with pytest.raises(ValueError, match="overlap"):
        chunk_text(text, doc_id="doc1", chunk_size=4, overlap=4)


def test_retriever_loads_tiny_folder_and_returns_top_k(tmp_path: Path) -> None:
    """Retriever indexes a tiny document folder and ranks relevant chunks highest."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "apollo.txt").write_text(
        "Apollo 11 landed Neil Armstrong and Buzz Aldrin on the Moon while Michael Collins orbited.",
        encoding="utf-8",
    )
    (docs_dir / "crispr.md").write_text(
        "CRISPR and the Cas9 enzyme allow targeted DNA genome editing guided by synthetic RNA.",
        encoding="utf-8",
    )
    (docs_dir / "steam.txt").write_text(
        "James Watt improved the steam engine with a separate condenser to save fuel.",
        encoding="utf-8",
    )

    loaded_chunks = load_and_chunk_folder(docs_dir, chunk_size=25, overlap=5)
    assert len(loaded_chunks) == 3

    embedder = HashingEmbedder(dimension=64)
    retriever = Retriever(embedder=embedder)
    count = retriever.add_folder(docs_dir, chunk_size=25, overlap=5)
    assert count == 3

    hits = retriever.search("Which enzyme works with CRISPR for DNA genome editing?", top_k=2)
    assert len(hits) == 2
    assert hits[0].doc_id == "crispr.md"
    assert hits[0].score >= hits[1].score

    # Verify SimilarityProvider compatibility with SignalExtractor
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    extractor = SignalExtractor(cfg, embedder=embedder, retriever=retriever)
    sig = extractor.extract("Which enzyme works with CRISPR for DNA genome editing?")
    assert sig.retrieval_similarity == pytest.approx(retriever.top_similarity("Which enzyme works with CRISPR for DNA genome editing?"), abs=1e-4)

    # Verify save and reload
    idx_dir = tmp_path / "saved_idx"
    retriever.save(idx_dir)
    reloaded = Retriever.load(idx_dir, embedder=embedder)
    assert reloaded.size == 3
    reloaded_hits = reloaded.search("James Watt separate condenser steam engine", top_k=1)
    assert reloaded_hits[0].doc_id == "steam.txt"


def test_build_squad_index_script_creates_persisted_index(tmp_path: Path) -> None:
    """build_squad_index indexes the SQuAD-style subset and answers sample lookups."""
    out_dir = tmp_path / "squad_idx"
    retriever, passage_count, chunk_count = build_squad_index(
        input_path="eval/data/squad_subset.json",
        output_dir=out_dir,
        chunk_size=50,
        overlap=10,
        use_hashing=True,
    )

    assert passage_count == 12
    assert chunk_count >= 12
    assert (out_dir / "chunks.json").is_file()
    assert (out_dir / "embeddings.npy").is_file()

    hits = retriever.search("Hubble Space Telescope Servicing Mission COSTAR corrective optics", top_k=2)
    assert len(hits) == 2
    assert "COSTAR" in hits[0].text
