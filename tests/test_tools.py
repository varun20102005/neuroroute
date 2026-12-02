"""Unit tests for neuroroute.tools (safe AST calculator and verification checks)."""

from __future__ import annotations

import pytest

from neuroroute.clients import MockClient
from neuroroute.config import load_config
from neuroroute.tools import (
    check_grounding,
    math_recompute_check,
    safe_calculate,
    verify_with_llm,
)


def test_safe_calculate_valid_arithmetic() -> None:
    """safe_calculate evaluates valid numeric arithmetic accurately."""
    res = safe_calculate("(12 + 8) * 3 / 4 - 5")
    assert res.ok is True
    assert res.value == pytest.approx(10.0)

    power = safe_calculate("2 ** 10 + (-4)")
    assert power.ok is True
    assert power.value == pytest.approx(1020.0)


@pytest.mark.parametrize(
    "unsafe_expr",
    [
        "__import__('os').system('echo pwned')",
        "eval('1 + 1')",
        "exec('import os')",
        "open('config.yaml').read()",
        "(lambda x: x + 1)(2)",
        "x + 1",
        "[1, 2, 3][0]",
        "True + 1",
        "2 ** 100000",
        "10 / 0",
        "",
    ],
)
def test_safe_calculate_rejects_unsafe_and_invalid_inputs(unsafe_expr: str) -> None:
    """safe_calculate rejects code execution, names, calls, huge exponents, and div-by-zero."""
    res = safe_calculate(unsafe_expr)
    assert res.ok is False
    assert res.value is None
    assert res.error


def test_math_recompute_check_match_and_mismatch() -> None:
    """math_recompute_check rewards matching arithmetic and penalizes mismatches."""
    matched = math_recompute_check("What is 25 * 4 + 10?", "The answer is 110.")
    assert matched.ok is True
    assert matched.matched is True
    assert matched.computed_value == pytest.approx(110.0)
    assert matched.score > 0.8

    mismatched = math_recompute_check("What is 25 * 4 + 10?", "The answer is 99.")
    assert mismatched.ok is True
    assert mismatched.matched is False
    assert mismatched.computed_value == pytest.approx(110.0)
    assert mismatched.score < 0.2

    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    client = MockClient(cfg, response_fn=lambda *_: "12 * 3")
    word_prob = math_recompute_check(
        "Three boxes each hold twelve apples. How many apples total?",
        "There are 36 apples.",
        client=client,
    )
    assert word_prob.ok is True
    assert word_prob.matched is True
    assert word_prob.llm_call is not None


def test_grounding_check_detects_supported_and_unsupported_claims() -> None:
    """check_grounding splits answer into claims and flags unsupported claims."""
    passages = [
        "Apollo 11 landed Neil Armstrong and Buzz Aldrin on the Moon on July 20, 1969. Michael Collins piloted Columbia."
    ]
    answer = (
        "Neil Armstrong and Buzz Aldrin landed on the Moon on July 20, 1969. "
        "They collected 999 kilograms of Martian diamonds."
    )
    res = check_grounding(answer, passages)

    assert res.total_claims == 2
    assert res.grounded is False
    assert len(res.supported_claims) == 1
    assert len(res.unsupported_claims) == 1
    assert "999 kilograms" in res.unsupported_claims[0]
    assert res.score == pytest.approx(0.5)


def test_verify_with_llm_parses_json_verdict() -> None:
    """verify_with_llm returns structured verdict and score from verifier model."""
    cfg = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    client = MockClient(cfg)
    ver = verify_with_llm(client, "Why is the sky blue?", "Rayleigh scattering scatters shorter blue wavelengths.")

    assert ver.verdict == "supported"
    assert ver.score > 0.8
    assert ver.llm_call is not None
