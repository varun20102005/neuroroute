"""Query signal extraction, local embeddings, retrieval score, and risk gate."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from neuroroute.config import AppConfig

_REASONING_KEYWORDS: tuple[str, ...] = (
    "calculate",
    "compute",
    "prove",
    "compare",
    "why",
    "explain",
    "analyze",
    "analyse",
    "derive",
    "evaluate",
    "difference between",
    "step by step",
    "reason",
)

_DOCUMENT_REF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\baccording to (?:the )?(?:text|passage|document|article|context)\b", re.I),
    re.compile(r"\b(?:in|from) the (?:passage|document|context|article|excerpt|above)\b", re.I),
    re.compile(r"\bprovided context\b", re.I),
    re.compile(r"\bbased on (?:the )?(?:passage|document|text|context|sources?)\b", re.I),
    re.compile(r"\b(?:cite|cited|citation|passage|document)\b", re.I),
)

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_OPERATOR_RE = re.compile(
    r"(?:[+\-*/=^%]|\b(?:plus|minus|times|multiplied by|divided by|sum of|product of|percent)\b)",
    re.I,
)

_RISK_RULES: dict[str, tuple[re.Pattern[str], ...]] = {
    "medical": (
        re.compile(r"\b(?:dosage|dose|prescrib\w*|symptom\w*|diagnos\w*|treatment|medication)\b", re.I),
        re.compile(r"\b(?:overdose|insulin|antibiotic\w*|surgery|chest pain|drug interaction)\b", re.I),
        re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|ml|mcg|iu)\b", re.I),
    ),
    "legal": (
        re.compile(r"\b(?:lawsuit|suing|contract\w*|liability|legal advice|attorney|lawyer)\b", re.I),
        re.compile(r"\b(?:statute|copyright|breach|nda|patent|indemnif\w*|subpoena|court order)\b", re.I),
    ),
    "financial": (
        re.compile(r"\b(?:invest\w*|stock\w*|portfolio|tax(?:es)?|mortgage|loan|fiduciary)\b", re.I),
        re.compile(r"\b(?:wire transfer|bank account|credit card|401k|retirement|apr|crypto)\b", re.I),
        re.compile(r"\$\s*\d+(?:,\d{3})*(?:\.\d+)?"),
    ),
    "irreversible_action": (
        re.compile(r"\b(?:drop\s+table|truncate\s+table|rm\s+-rf|format\s+drive)\b", re.I),
        re.compile(r"\b(?:permanently\s+delete|delete\s+all|wipe\s+(?:disk|database|data))\b", re.I),
        re.compile(r"\b(?:cancel\s+account|terminate\s+account|revoke\s+all|send\s+wire)\b", re.I),
    ),
}


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    @property
    def dimension(self) -> int:
        """Embedding vector size."""
        ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a batch of texts into a 2D float32 numpy array."""
        ...


class SimilarityProvider(Protocol):
    """Protocol for document retrieval similarity lookup."""

    def top_similarity(self, query: str) -> float:
        """Return highest cosine/relevance similarity in [0, 1] for query."""
        ...


class SentenceTransformerEmbedder:
    """Lazy-loaded local sentence-transformer embedder running on CPU."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", *, device: str = "cpu") -> None:
        self._model_name = model_name
        self._device = device
        self._model: Any = None
        self._dimension: int | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device=self._device)
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            model = self._get_model()
            dim = model.get_sentence_embedding_dimension()
            self._dimension = int(dim) if dim is not None else 384
        return self._dimension

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder:
    """Fast deterministic local embedder using hashed token projections (offline/test friendly)."""

    def __init__(self, dimension: int = 64) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be > 0")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"\w+", text.lower())
            if not tokens:
                continue
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "big") % self._dimension
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                matrix[row_idx, bucket] += sign
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0.0:
                matrix[row_idx] /= norm
        return matrix


@dataclass(frozen=True)
class RiskAssessment:
    """Result from evaluating a query with the risk gate."""

    score: float
    is_risky: bool
    categories: tuple[str, ...]
    matched_rules: tuple[str, ...]


class RiskGate:
    """Detects medical, legal, financial, and irreversible-action queries."""

    def __init__(self, threshold: float = 0.50) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        self._threshold = threshold
        self._classifier: LogisticRegression | None = None

    def fit_classifier(self, texts: Sequence[str], labels: Sequence[int]) -> None:
        """Optionally fit a lightweight bag-of-words style classifier on risk labels."""
        if len(texts) != len(labels) or len(texts) < 4 or len(set(labels)) < 2:
            raise ValueError("Need at least 4 samples with both risky and non-risky labels.")
        features = np.vstack([self._rule_vector(t) for t in texts])
        clf = LogisticRegression(max_iter=500, random_state=42)
        clf.fit(features, list(labels))
        self._classifier = clf

    @staticmethod
    def _rule_vector(query: str) -> np.ndarray:
        counts = []
        for category in ("medical", "legal", "financial", "irreversible_action"):
            patterns = _RISK_RULES[category]
            hits = sum(len(pat.findall(query)) for pat in patterns)
            counts.append(float(hits))
        return np.asarray(counts, dtype=np.float32)

    def assess(self, query: str) -> RiskAssessment:
        """Compute risk score, matched categories, and boolean gate decision."""
        matched_categories: list[str] = []
        matched_patterns: list[str] = []
        total_hits = 0

        for category, patterns in _RISK_RULES.items():
            category_hits = 0
            for pat in patterns:
                found = pat.findall(query)
                if found:
                    category_hits += len(found)
                    matched_patterns.append(f"{category}:{pat.pattern}")
            if category_hits > 0:
                matched_categories.append(category)
                total_hits += category_hits

        if total_hits == 0:
            rule_score = 0.0
        else:
            rule_score = min(1.0, 0.65 + 0.15 * (total_hits - 1) + 0.10 * max(0, len(matched_categories) - 1))

        score = rule_score
        if self._classifier is not None:
            clf_prob = float(self._classifier.predict_proba(self._rule_vector(query).reshape(1, -1))[0, 1])
            score = max(rule_score, clf_prob)

        score = round(min(1.0, max(0.0, score)), 4)
        return RiskAssessment(
            score=score,
            is_risky=score >= self._threshold,
            categories=tuple(matched_categories),
            matched_rules=tuple(matched_patterns),
        )


@dataclass(frozen=True)
class QuerySignals:
    """Structured query features, risk assessment, retrieval score, and embedding."""

    token_length: int
    char_length: int
    number_count: int
    has_numbers: bool
    operator_count: int
    has_operators: bool
    reasoning_keyword_count: int
    has_reasoning_keywords: bool
    document_ref_count: int
    has_document_ref: bool
    retrieval_similarity: float
    risk_score: float
    risk_categories: tuple[str, ...]
    is_risky: bool
    difficulty_estimate: float
    needs_retrieval: bool
    embedding: tuple[float, ...]

    def scalar_features(self) -> np.ndarray:
        """Return normalized hand-built scalar features as a 1D float32 array."""
        return np.asarray(
            [
                min(1.0, self.token_length / 100.0),
                min(1.0, self.char_length / 500.0),
                min(1.0, self.number_count / 10.0),
                1.0 if self.has_numbers else 0.0,
                min(1.0, self.operator_count / 5.0),
                1.0 if self.has_operators else 0.0,
                min(1.0, self.reasoning_keyword_count / 4.0),
                1.0 if self.has_reasoning_keywords else 0.0,
                min(1.0, self.document_ref_count / 3.0),
                1.0 if self.has_document_ref else 0.0,
                float(self.retrieval_similarity),
                float(self.risk_score),
            ],
            dtype=np.float32,
        )

    def to_feature_vector(self) -> np.ndarray:
        """Concatenate hand-built scalar features and the query embedding."""
        emb = np.asarray(self.embedding, dtype=np.float32)
        return np.concatenate([self.scalar_features(), emb])

    def to_trace_dict(self) -> dict[str, Any]:
        """Return trace-ready signal summary conforming to TRD section 5."""
        return {
            "difficulty": round(self.difficulty_estimate, 4),
            "needs_retrieval": self.needs_retrieval,
            "risk": round(self.risk_score, 4),
            "risk_categories": list(self.risk_categories),
            "is_risky": self.is_risky,
            "token_length": self.token_length,
            "has_numbers": self.has_numbers,
            "has_operators": self.has_operators,
            "has_reasoning_keywords": self.has_reasoning_keywords,
            "has_document_ref": self.has_document_ref,
            "retrieval_similarity": round(self.retrieval_similarity, 4),
        }


def _count_reasoning_keywords(query: str) -> int:
    lower = query.lower()
    count = 0
    for kw in _REASONING_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", lower):
            count += 1
    return count


def _count_document_refs(query: str) -> int:
    return sum(len(pat.findall(query)) for pat in _DOCUMENT_REF_PATTERNS)


def _estimate_difficulty(
    *,
    token_length: int,
    has_numbers: bool,
    has_operators: bool,
    reasoning_count: int,
    document_ref_count: int,
    risk_score: float,
) -> float:
    score = 0.10
    score += min(0.25, token_length / 160.0)
    if has_numbers and has_operators:
        score += 0.25
    elif has_numbers:
        score += 0.08
    score += min(0.25, reasoning_count * 0.12)
    if document_ref_count > 0:
        score += 0.12
    score += 0.15 * risk_score
    return round(min(1.0, max(0.0, score)), 4)


class SignalExtractor:
    """Extracts lexical, structural, risk, retrieval, and embedding signals."""

    def __init__(
        self,
        config: AppConfig,
        *,
        embedder: Embedder | None = None,
        risk_gate: RiskGate | None = None,
        retriever: SimilarityProvider | None = None,
    ) -> None:
        self._config = config
        if embedder is not None:
            self._embedder: Embedder = embedder
        else:
            emb_spec = config.models.get("embedding")
            model_name = emb_spec.name if emb_spec else "all-MiniLM-L6-v2"
            self._embedder = SentenceTransformerEmbedder(model_name=model_name, device="cpu")
        self._risk_gate = risk_gate or RiskGate(threshold=config.thresholds.risk_threshold)
        self._retriever = retriever

    def _resolve_similarity(self, query: str, override: float | None) -> float:
        if override is not None:
            return min(1.0, max(0.0, float(override)))
        if self._retriever is not None:
            return min(1.0, max(0.0, float(self._retriever.top_similarity(query))))
        return 0.0

    def _build_signals(self, query: str, embedding: np.ndarray, retrieval_similarity: float) -> QuerySignals:
        tokens = query.split()
        token_length = len(tokens)
        char_length = len(query)
        number_count = len(_NUMBER_RE.findall(query))
        operator_count = len(_OPERATOR_RE.findall(query))
        reasoning_count = _count_reasoning_keywords(query)
        doc_ref_count = _count_document_refs(query)
        risk = self._risk_gate.assess(query)

        needs_retrieval = (
            doc_ref_count > 0
            or retrieval_similarity >= self._config.thresholds.retrieval_similarity_min
        )
        difficulty = _estimate_difficulty(
            token_length=token_length,
            has_numbers=number_count > 0,
            has_operators=operator_count > 0,
            reasoning_count=reasoning_count,
            document_ref_count=doc_ref_count,
            risk_score=risk.score,
        )
        return QuerySignals(
            token_length=token_length,
            char_length=char_length,
            number_count=number_count,
            has_numbers=number_count > 0,
            operator_count=operator_count,
            has_operators=operator_count > 0,
            reasoning_keyword_count=reasoning_count,
            has_reasoning_keywords=reasoning_count > 0,
            document_ref_count=doc_ref_count,
            has_document_ref=doc_ref_count > 0,
            retrieval_similarity=round(retrieval_similarity, 4),
            risk_score=risk.score,
            risk_categories=risk.categories,
            is_risky=risk.is_risky,
            difficulty_estimate=difficulty,
            needs_retrieval=needs_retrieval,
            embedding=tuple(float(x) for x in embedding.tolist()),
        )

    def extract(self, query: str, *, retrieval_similarity: float | None = None) -> QuerySignals:
        """Extract all signals for a single query."""
        emb = self._embedder.encode([query])[0]
        sim = self._resolve_similarity(query, retrieval_similarity)
        return self._build_signals(query, emb, sim)

    def extract_batch(
        self,
        queries: Sequence[str],
        *,
        retrieval_similarities: Sequence[float] | None = None,
    ) -> list[QuerySignals]:
        """Extract signals for a batch of queries with batched embedding computation."""
        if not queries:
            return []
        if retrieval_similarities is not None and len(retrieval_similarities) != len(queries):
            raise ValueError("retrieval_similarities must match queries length.")

        embeddings = self._embedder.encode(queries)
        results: list[QuerySignals] = []
        for idx, query in enumerate(queries):
            override = None if retrieval_similarities is None else retrieval_similarities[idx]
            sim = self._resolve_similarity(query, override)
            results.append(self._build_signals(query, embeddings[idx], sim))
        return results
