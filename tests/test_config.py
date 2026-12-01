"""Unit tests for neuroroute.config."""

from pathlib import Path

import pytest

from neuroroute.config import get_api_key, load_config, parse_env_file


def test_load_default_config_and_placeholder_prices() -> None:
    """Default config.yaml loads expected roles, thresholds, and placeholder flags."""
    cfg = load_config(config_path="config.yaml", env={}, env_file=None)

    assert set(cfg.models.keys()) == {"small", "mid", "large", "verifier", "embedding"}
    assert cfg.models["small"].provider == "groq"
    assert cfg.models["large"].provider == "gemini"
    assert cfg.thresholds.router_confidence_min == pytest.approx(0.60)
    assert cfg.thresholds.max_escalations == 2
    assert cfg.budget.max_latency_ms == 5000
    assert cfg.has_placeholder_prices() is True

    small_price = cfg.get_price(cfg.models["small"].name)
    assert small_price is not None
    assert small_price.is_placeholder is True
    assert "PLACEHOLDER" in small_price.note


def test_env_overrides_models_and_db_path(tmp_path: Path) -> None:
    """Environment variables override model names, config path, and db_path."""
    config_file = tmp_path / "custom.yaml"
    config_file.write_text(
        """
models:
  small:
    provider: groq
    name: default-small
prices:
  override-small:
    input_per_1m_usd: 0.1
    output_per_1m_usd: 0.2
    is_placeholder: false
thresholds:
  router_confidence_min: 0.65
  max_escalations: 1
cache:
  db_path: data/default.db
""",
        encoding="utf-8",
    )

    env = {
        "NEUROROUTE_CONFIG_PATH": str(config_file),
        "NEUROROUTE_SMALL_MODEL": "override-small",
        "NEUROROUTE_DB_PATH": str(tmp_path / "override.db"),
    }
    cfg = load_config(env=env, env_file=None)

    assert cfg.models["small"].name == "override-small"
    assert cfg.thresholds.router_confidence_min == pytest.approx(0.65)
    assert cfg.thresholds.max_escalations == 1
    assert cfg.cache.db_path == tmp_path / "override.db"
    assert cfg.has_placeholder_prices() is False


def test_dotenv_parsing_and_api_key_lookup(tmp_path: Path) -> None:
    """API keys are read via env/.env without storing secrets inside AppConfig."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        'GROQ_API_KEY="test-groq-key"\n# comment\nGEMINI_API_KEY=\n',
        encoding="utf-8",
    )

    parsed = parse_env_file(env_file)
    assert parsed["GROQ_API_KEY"] == "test-groq-key"
    assert get_api_key("groq", env={}, env_file=env_file) == "test-groq-key"
    assert get_api_key("gemini", env={}, env_file=env_file) is None
    assert get_api_key("gemini", env={"GEMINI_API_KEY": "override-key"}, env_file=env_file) == "override-key"


def test_invalid_threshold_raises_value_error(tmp_path: Path) -> None:
    """Out-of-range thresholds fail validation."""
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text(
        """
thresholds:
  router_confidence_min: 1.5
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="router_confidence_min"):
        load_config(config_path=bad_config, env={}, env_file=None)


def test_use_mock_env_override() -> None:
    """USE_MOCK environment variable toggles client.use_mock."""
    cfg_mock = load_config(config_path="config.yaml", env={"USE_MOCK": "true"}, env_file=None)
    cfg_live = load_config(config_path="config.yaml", env={"USE_MOCK": "false"}, env_file=None)

    assert cfg_mock.client.use_mock is True
    assert cfg_live.client.use_mock is False
    assert cfg_live.client.timeout_seconds == pytest.approx(30.0)
    assert cfg_live.client.max_retries == 3
