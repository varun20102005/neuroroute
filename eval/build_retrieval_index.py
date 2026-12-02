"""Build a persistent retrieval index from SQuAD-style evaluation passages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from neuroroute.config import load_config
from neuroroute.retrieval import Retriever, resolve_embedder
from neuroroute.signals import Embedder

DEFAULT_SQUAD_INPUT = Path("eval/data/squad_subset.json")
DEFAULT_INDEX_OUTPUT = Path("data/squad_index")


def extract_squad_passages(payload: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Extract unique passage records from SQuAD v1/v2 JSON or a flat passage list."""
    passages: list[dict[str, Any]] = []
    seen_contexts: set[str] = set()

    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        for idx, item in enumerate(payload):
            context = str(item.get("context") or item.get("text") or "").strip()
            if not context or context in seen_contexts:
                continue
            seen_contexts.add(context)
            passages.append(
                {
                    "doc_id": str(item.get("doc_id") or item.get("id") or f"squad_{idx}"),
                    "title": str(item.get("title") or f"doc_{idx}"),
                    "context": context,
                }
            )
        return passages

    data = payload.get("data", [])
    for article_idx, article in enumerate(data):
        title = str(article.get("title") or f"article_{article_idx}")
        for para_idx, para in enumerate(article.get("paragraphs", [])):
            context = str(para.get("context") or "").strip()
            if not context or context in seen_contexts:
                continue
            seen_contexts.add(context)
            passages.append(
                {
                    "doc_id": f"{title.lower().replace(' ', '_')}::{para_idx}",
                    "title": title,
                    "context": context,
                }
            )
    return passages


def build_squad_index(
    *,
    input_path: Path | str = DEFAULT_SQUAD_INPUT,
    output_dir: Path | str = DEFAULT_INDEX_OUTPUT,
    chunk_size: int = 80,
    overlap: int = 20,
    use_hashing: bool = False,
    embedder: Embedder | None = None,
) -> tuple[Retriever, int, int]:
    """Load SQuAD passages, chunk with overlap, embed, and save the index to disk."""
    src_path = Path(input_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"SQuAD subset file not found: {src_path}")

    raw_payload = json.loads(src_path.read_text(encoding="utf-8"))
    passages = extract_squad_passages(raw_payload)
    cfg = load_config() if Path("config.yaml").is_file() else None
    resolved_embedder = resolve_embedder(cfg, embedder=embedder, use_hashing=use_hashing)

    retriever = Retriever(cfg, embedder=resolved_embedder)
    chunk_count = retriever.add_passages(passages, chunk_size=chunk_size, overlap=overlap)
    retriever.save(output_dir)
    return retriever, len(passages), chunk_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a retrieval index from SQuAD-style passages.")
    parser.add_argument("--input", type=Path, default=DEFAULT_SQUAD_INPUT, help="Path to SQuAD JSON file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_INDEX_OUTPUT, help="Output directory for index.")
    parser.add_argument("--chunk-size", type=int, default=80, help="Words per chunk.")
    parser.add_argument("--overlap", type=int, default=20, help="Overlapping words between chunks.")
    parser.add_argument(
        "--offline-hash",
        action="store_true",
        help="Use deterministic HashingEmbedder instead of sentence-transformers.",
    )
    args = parser.parse_args()

    _, passage_count, chunk_count = build_squad_index(
        input_path=args.input,
        output_dir=args.output,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        use_hashing=args.offline_hash,
    )
    print(f"Indexed {passage_count} passages into {chunk_count} chunks at {args.output}")


if __name__ == "__main__":
    main()
