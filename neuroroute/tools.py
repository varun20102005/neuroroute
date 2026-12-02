"""Safe arithmetic tool and task-specific evidence verification helpers."""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from neuroroute.clients.base import ClientError, GenerationResult, LLMClient
from neuroroute.signals import Embedder

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_EXPONENT = 1000.0
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "she",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "which",
        "who",
        "will",
        "with",
    }
)


@dataclass(frozen=True)
class CalculatorResult:
    """Result from safely evaluating an arithmetic expression via AST."""

    ok: bool
    expression: str
    value: float | None = None
    error: str | None = None


@dataclass(frozen=True)
class MathRecomputeResult:
    """Result from recomputing a math problem and comparing against an answer."""

    ok: bool
    matched: bool
    expression: str
    computed_value: float | None
    answer_value: float | None
    score: float
    reason: str
    llm_call: GenerationResult | None = None


@dataclass(frozen=True)
class GroundingResult:
    """Claim-by-claim grounding check against retrieved source passages."""

    grounded: bool
    score: float
    total_claims: int
    supported_claims: tuple[str, ...]
    unsupported_claims: tuple[str, ...]
    claim_details: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class VerifierResult:
    """Structured verdict returned by the independent verifier model."""

    verdict: str
    score: float
    reason: str
    llm_call: GenerationResult | None = None


def _eval_ast_node(node: ast.AST) -> float:
    """Recursively evaluate an AST restricted strictly to numeric literals and arithmetic."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Disallowed constant type: {type(node.value).__name__}")
        val = float(node.value)
        if not math.isfinite(val):
            raise ValueError("Non-finite numeric constant.")
        return val

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
        return float(op_fn(_eval_ast_node(node.operand)))

    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent magnitude exceeds safe limit ({_MAX_EXPONENT}).")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
            raise ZeroDivisionError("Division by zero.")
        result = float(op_fn(left, right))
        if not math.isfinite(result):
            raise ValueError("Arithmetic result is not finite.")
        return result

    raise ValueError(f"Disallowed syntax element: {type(node).__name__}")


def safe_calculate(expression: str) -> CalculatorResult:
    """Safely evaluate an arithmetic expression using Python's ast module."""
    cleaned = expression.strip()
    if not cleaned:
        return CalculatorResult(ok=False, expression=cleaned, error="Empty arithmetic expression.")
    if len(cleaned) > 256:
        return CalculatorResult(ok=False, expression=cleaned, error="Expression exceeds 256 characters.")

    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_ast_node(tree)
        return CalculatorResult(ok=True, expression=cleaned, value=value)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return CalculatorResult(ok=False, expression=cleaned, error=str(exc))


def extract_arithmetic_expression(text: str) -> str | None:
    """Extract the most likely arithmetic expression from free-form text or model output."""
    cleaned = text.strip().replace("×", "*").replace("÷", "/")
    # Prefer expressions explicitly inside code ticks or after '=' / 'expression:'
    for pattern in (
        r"`([^`]+)`",
        r"(?:expression|expr)\s*[:=]\s*([0-9+\-*/().%\s]+)",
    ):
        match = re.search(pattern, cleaned, re.I)
        if match:
            candidate = match.group(1).strip()
            if safe_calculate(candidate).ok:
                return candidate

    candidates = re.findall(r"[\d().+\-*/%\s]{3,}", cleaned)
    for candidate in sorted(candidates, key=len, reverse=True):
        stripped = candidate.strip()
        if any(op in stripped for op in "+-*/%"):
            if safe_calculate(stripped).ok:
                return stripped
    return None


def extract_answer_number(text: str) -> float | None:
    """Extract the primary final numeric value from an answer string."""
    if not text.strip():
        return None
    normalized = text.replace(",", "")
    # Prefer number after '=' or 'is' or '####' (GSM8K style)
    for pattern in (
        r"####\s*([-+]?\d+(?:\.\d+)?)",
        r"=\s*([-+]?\d+(?:\.\d+)?)",
        r"(?:answer|result|total)\s+(?:is|=)\s*\$?\s*([-+]?\d+(?:\.\d+)?)",
    ):
        matches = re.findall(pattern, normalized, re.I)
        if matches:
            return float(matches[-1])

    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", normalized)
    if not numbers:
        return None
    return float(numbers[-1])


def numbers_match(a: float, b: float, *, rel_tol: float = 1e-4, abs_tol: float = 1e-6) -> bool:
    """Compare two floats with tolerance suitable for integer and decimal math answers."""
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def math_recompute_check(
    query: str,
    answer: str,
    *,
    expression: str | None = None,
    client: LLMClient | None = None,
    model_key: str = "small",
) -> MathRecomputeResult:
    """Recompute a math problem via calculator_tool and compare with the proposed answer."""
    llm_call: GenerationResult | None = None
    resolved_expr = expression.strip() if expression else ""

    if not resolved_expr:
        resolved_expr = extract_arithmetic_expression(query) or ""

    if not resolved_expr and client is not None:
        prompt = (
            "Write only a single arithmetic expression using numbers and + - * / ( ) "
            "that computes the answer to this math problem. Output only the expression.\n\n"
            f"Problem: {query}"
        )
        try:
            llm_call = client.generate(prompt, model_key=model_key, temperature=0.0, max_tokens=64)
            resolved_expr = extract_arithmetic_expression(llm_call.text) or llm_call.text.strip()
        except ClientError:
            resolved_expr = ""

    if not resolved_expr:
        resolved_expr = extract_arithmetic_expression(answer) or ""

    calc = safe_calculate(resolved_expr) if resolved_expr else CalculatorResult(
        ok=False, expression="", error="No arithmetic expression available."
    )
    ans_val = extract_answer_number(answer)

    if not calc.ok or calc.value is None:
        return MathRecomputeResult(
            ok=False,
            matched=False,
            expression=resolved_expr,
            computed_value=None,
            answer_value=ans_val,
            score=0.20,
            reason=f"Calculator failed: {calc.error}",
            llm_call=llm_call,
        )

    if ans_val is None:
        return MathRecomputeResult(
            ok=True,
            matched=False,
            expression=resolved_expr,
            computed_value=calc.value,
            answer_value=None,
            score=0.15,
            reason="Could not extract a numeric answer to compare against recomputed value.",
            llm_call=llm_call,
        )

    is_match = numbers_match(calc.value, ans_val)
    return MathRecomputeResult(
        ok=True,
        matched=is_match,
        expression=resolved_expr,
        computed_value=calc.value,
        answer_value=ans_val,
        score=0.95 if is_match else 0.05,
        reason=(
            f"Recomputed {calc.value} matches answer {ans_val}."
            if is_match
            else f"Mismatch: recomputed {calc.value} != answer {ans_val}."
        ),
        llm_call=llm_call,
    )


def split_claims(answer: str) -> list[str]:
    """Split an answer into non-empty sentence/clause claims."""
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
    claims: list[str] = []
    for part in raw_parts:
        cleaned = part.strip(" -\t\r\n")
        if len(cleaned) >= 3:
            claims.append(cleaned)
    return claims


def _content_tokens(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1 or tok.isdigit()}


def _numeric_tokens(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", text.replace(",", "")))


def _passage_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if hasattr(item, "text"):
        return str(item.text)
    if isinstance(item, Mapping):
        return str(item.get("text") or item.get("context") or "")
    return str(item)


def check_grounding(
    answer: str,
    passages: Sequence[Any],
    *,
    embedder: Embedder | None = None,
    min_overlap: float = 0.40,
) -> GroundingResult:
    """Check each claim in answer against retrieved passages and list unsupported claims."""
    claims = split_claims(answer)
    passage_texts = [_passage_text(p) for p in passages if _passage_text(p).strip()]

    if not claims:
        return GroundingResult(
            grounded=False,
            score=0.0,
            total_claims=0,
            supported_claims=(),
            unsupported_claims=(),
            claim_details=(),
        )

    if not passage_texts:
        details = tuple(
            {"claim": claim, "supported": False, "support_score": 0.0, "reason": "no passages"}
            for claim in claims
        )
        return GroundingResult(
            grounded=False,
            score=0.0,
            total_claims=len(claims),
            supported_claims=(),
            unsupported_claims=tuple(claims),
            claim_details=details,
        )

    passage_tokens = [_content_tokens(p) for p in passage_texts]
    passage_numbers = [_numeric_tokens(p) for p in passage_texts]

    supported: list[str] = []
    unsupported: list[str] = []
    details_list: list[dict[str, Any]] = []

    passage_embs = embedder.encode(passage_texts) if embedder is not None else None
    claim_embs = embedder.encode(claims) if embedder is not None else None

    for idx, claim in enumerate(claims):
        c_tokens = _content_tokens(claim)
        c_nums = _numeric_tokens(claim)
        best_score = 0.0
        missing_nums = bool(c_nums)

        for p_idx, p_toks in enumerate(passage_tokens):
            lexical = (len(c_tokens & p_toks) / len(c_tokens)) if c_tokens else 0.0
            nums_ok = c_nums.issubset(passage_numbers[p_idx]) if c_nums else True
            if nums_ok:
                missing_nums = False
            score = lexical
            if passage_embs is not None and claim_embs is not None:
                cos = float(claim_embs[idx] @ passage_embs[p_idx])
                score = max(lexical, 0.5 * lexical + 0.5 * max(0.0, cos))
            if c_nums and not nums_ok:
                score = min(score, 0.25)
            best_score = max(best_score, score)

        is_supported = best_score >= min_overlap and not missing_nums
        if is_supported:
            supported.append(claim)
        else:
            unsupported.append(claim)
        details_list.append(
            {
                "claim": claim,
                "supported": is_supported,
                "support_score": round(best_score, 4),
                "missing_numbers": missing_nums,
            }
        )

    overall_score = len(supported) / len(claims)
    return GroundingResult(
        grounded=len(unsupported) == 0,
        score=round(overall_score, 4),
        total_claims=len(claims),
        supported_claims=tuple(supported),
        unsupported_claims=tuple(unsupported),
        claim_details=tuple(details_list),
    )


def verify_with_llm(
    client: LLMClient,
    query: str,
    answer: str,
    *,
    passages: Sequence[Any] = (),
    model_key: str = "verifier",
) -> VerifierResult:
    """Run an independent verifier LLM returning a structured verdict and score."""
    context_block = ""
    if passages:
        joined = "\n".join(f"- {_passage_text(p)}" for p in passages[:3])
        context_block = f"\nSource passages:\n{joined}\n"

    prompt = (
        "Verify whether the proposed answer is accurate, complete, and consistent with the query"
        " and any provided passages. Respond with strict JSON only: "
        '{"verdict": "supported"|"unsupported"|"unsure", "score": <0.0-1.0>, "reason": "<short reason>"}.\n\n'
        f"Query: {query}\n{context_block}\nProposed answer: {answer}"
    )
    try:
        call_res = client.generate(prompt, model_key=model_key, temperature=0.0, max_tokens=200)
    except ClientError as exc:
        return VerifierResult(verdict="unsure", score=0.5, reason=f"Verifier error: {exc}", llm_call=None)

    raw = call_res.text.strip()
    match = re.search(r"\{.*\}", raw, re.S)
    candidate = match.group(0) if match else raw
    try:
        import json

        data = json.loads(candidate)
        verdict = str(data.get("verdict", "unsure")).lower()
        if verdict not in {"supported", "unsupported", "unsure"}:
            verdict = "unsure"
        score = float(data.get("score", 0.5 if verdict == "unsure" else (0.9 if verdict == "supported" else 0.1)))
        score = max(0.0, min(1.0, score))
        reason = str(data.get("reason", ""))
        return VerifierResult(verdict=verdict, score=round(score, 4), reason=reason, llm_call=call_res)
    except (ValueError, TypeError):
        return VerifierResult(
            verdict="unsure",
            score=0.5,
            reason="Verifier returned non-JSON output.",
            llm_call=call_res,
        )
