"""Document loading, overlapping chunking, local embedding, and numpy cosine index."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from neuroroute.config import AppConfig
from neuroroute.signals import Embedder, HashingEmbedder, SentenceTransformerEmbedder


@dataclass(frozen=True)
class DocumentChunk:
    """A single text chunk with source provenance."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    start_word: int
    end_word: int
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved document chunk paired with its cosine similarity score."""

    chunk: DocumentChunk
    score: float

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id

    @property
    def source(self) -> str:
        return self.chunk.source

    @property
    def text(self) -> str:
        return self.chunk.text


def load_text_documents(
    folder: Path | str,
    *,
    extensions: tuple[str, ...] = (".txt", ".md"),
) -> list[tuple[str, str, str]]:
    """Load text files recursively from a folder as (doc_id, source, text) tuples."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Document folder not found: {root}")

    ext_set = {ext.lower() for ext in extensions}
    documents: list[tuple[str, str, str]] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in ext_set:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                rel = path.relative_to(root).as_posix()
                documents.append((rel, str(path), text))
    return documents


def chunk_text(
    text: str,
    *,
    doc_id: str,
    source: str = "",
    chunk_size: int = 120,
    overlap: int = 30,
    metadata: Mapping[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Split text into overlapping word-window chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size.")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[DocumentChunk] = []
    chunk_num = 0
    for start in range(0, len(words), step):
        end = min(len(words), start + chunk_size)
        chunk_words = words[start:end]
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc_id}::chunk_{chunk_num}",
                doc_id=doc_id,
                source=source or doc_id,
                text=" ".join(chunk_words),
                start_word=start,
                end_word=end,
                metadata=dict(metadata) if metadata is not None else None,
            )
        )
        chunk_num += 1
        if end >= len(words):
            break
    return chunks


def load_and_chunk_folder(
    folder: Path | str,
    *,
    chunk_size: int = 120,
    overlap: int = 30,
    extensions: tuple[str, ...] = (".txt", ".md"),
) -> list[DocumentChunk]:
    """Load all text documents in a folder and chunk them with overlap."""
    docs = load_text_documents(folder, extensions=extensions)
    all_chunks: list[DocumentChunk] = []
    for doc_id, source, text in docs:
        all_chunks.extend(
            chunk_text(
                text,
                doc_id=doc_id,
                source=source,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
    return all_chunks


def chunk_passages(
    passages: Sequence[Mapping[str, Any] | str],
    *,
    chunk_size: int = 120,
    overlap: int = 30,
) -> list[DocumentChunk]:
    """Chunk a sequence of passage dicts or raw strings into DocumentChunks."""
    all_chunks: list[DocumentChunk] = []
    for idx, entry in enumerate(passages):
        if isinstance(entry, str):
            doc_id = f"passage_{idx}"
            source = doc_id
            text = entry
            meta = None
        else:
            doc_id = str(entry.get("doc_id") or entry.get("id") or f"passage_{idx}")
            source = str(entry.get("source") or entry.get("title") or doc_id)
            text = str(entry.get("context") or entry.get("text") or "")
            meta = {k: v for k, v in entry.items() if k not in {"context", "text"}}
        if text.strip():
            all_chunks.extend(
                chunk_text(
                    text,
                    doc_id=doc_id,
                    source=source,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    metadata=meta,
                )
            )
    return all_chunks


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 array safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def resolve_embedder(
    config: AppConfig | None = None,
    *,
    embedder: Embedder | None = None,
    use_hashing: bool = False,
) -> Embedder:
    """Build or return an Embedder matching config and offline preferences."""
    if embedder is not None:
        return embedder
    if use_hashing:
        return HashingEmbedder(dimension=512)
    model_name = "all-MiniLM-L6-v2"
    if config is not None and "embedding" in config.models:
        model_name = config.models["embedding"].name
    return SentenceTransformerEmbedder(model_name=model_name, device="cpu")


class Retriever:
    """In-memory and disk-serializable numpy cosine-similarity retriever."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        embedder: Embedder | None = None,
    ) -> None:
        self._embedder = resolve_embedder(config, embedder=embedder)
        self._chunks: list[DocumentChunk] = []
        self._embeddings: np.ndarray | None = None

    @property
    def size(self) -> int:
        """Number of indexed chunks."""
        return len(self._chunks)

    @property
    def chunks(self) -> list[DocumentChunk]:
        """Return shallow copy of indexed chunks."""
        return list(self._chunks)

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Embed and append DocumentChunks to the numpy index."""
        if not chunks:
            return 0
        texts = [chunk.text for chunk in chunks]
        vectors = _normalize_rows(self._embedder.encode(texts))
        if self._embeddings is None:
            self._embeddings = vectors
        else:
            self._embeddings = np.vstack([self._embeddings, vectors])
        self._chunks.extend(chunks)
        return len(chunks)

    def add_folder(
        self,
        folder: Path | str,
        *,
        chunk_size: int = 120,
        overlap: int = 30,
        extensions: tuple[str, ...] = (".txt", ".md"),
    ) -> int:
        """Load, chunk, embed, and index all text documents in a folder."""
        chunks = load_and_chunk_folder(
            folder,
            chunk_size=chunk_size,
            overlap=overlap,
            extensions=extensions,
        )
        return self.add_chunks(chunks)

    def add_passages(
        self,
        passages: Sequence[Mapping[str, Any] | str],
        *,
        chunk_size: int = 120,
        overlap: int = 30,
    ) -> int:
        """Chunk, embed, and index a sequence of passages."""
        chunks = chunk_passages(passages, chunk_size=chunk_size, overlap=overlap)
        return self.add_chunks(chunks)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return top-k chunks ordered by cosine similarity descending."""
        if top_k <= 0:
            raise ValueError("top_k must be > 0.")
        if self._embeddings is None or not self._chunks:
            return []

        q_vec = _normalize_rows(self._embedder.encode([query]))[0]
        scores = self._embeddings @ q_vec
        k = min(top_k, len(self._chunks))
        top_indices = np.argsort(scores)[::-1][:k]
        return [
            RetrievedChunk(
                chunk=self._chunks[int(idx)],
                score=round(float(scores[int(idx)]), 6),
            )
            for idx in top_indices
        ]

    def top_similarity(self, query: str) -> float:
        """Implement SimilarityProvider: return highest non-negative similarity score."""
        hits = self.search(query, top_k=1)
        if not hits:
            return 0.0
        return max(0.0, min(1.0, float(hits[0].score)))

    def save(self, index_dir: Path | str) -> Path:
        """Persist chunks metadata and normalized numpy embeddings to disk."""
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        chunks_path = out_dir / "chunks.json"
        emb_path = out_dir / "embeddings.npy"

        serialized = [asdict(chunk) for chunk in self._chunks]
        chunks_path.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")
        embeddings = (
            self._embeddings
            if self._embeddings is not None
            else np.zeros((0, self._embedder.dimension), dtype=np.float32)
        )
        np.save(emb_path, embeddings)
        return out_dir

    @classmethod
    def load(
        cls,
        index_dir: Path | str,
        *,
        config: AppConfig | None = None,
        embedder: Embedder | None = None,
    ) -> Retriever:
        """Reload a persisted Retriever index from disk."""
        src_dir = Path(index_dir)
        chunks_path = src_dir / "chunks.json"
        emb_path = src_dir / "embeddings.npy"
        if not chunks_path.is_file() or not emb_path.is_file():
            raise FileNotFoundError(f"Index files not found in {src_dir}")

        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [DocumentChunk(**item) for item in raw_chunks]
        embeddings = np.load(emb_path)

        instance = cls(config=config, embedder=embedder)
        instance._chunks = chunks
        instance._embeddings = np.asarray(embeddings, dtype=np.float32) if len(chunks) > 0 else None
        return instance
