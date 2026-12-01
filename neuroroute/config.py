"""Configuration loader for NeuroRoute.

Loads model specifications, placeholder/configured pricing, thresholds, budget
defaults, and cache settings from a YAML file and environment variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

DEFAULT_CONFIG_PATH = Path("config.yaml")
DEFAULT_ENV_PATH = Path(".env")

_MODEL_ENV_VARS: dict[str, str] = {
    "small": "NEUROROUTE_SMALL_MODEL",
    "mid": "NEUROROUTE_MID_MODEL",
    "large": "NEUROROUTE_LARGE_MODEL",
    "verifier": "NEUROROUTE_VERIFIER_MODEL",
    "embedding": "NEUROROUTE_EMBEDDING_MODEL",
}

_PROVIDER_API_KEY_VARS: dict[str, str] = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a logical model role."""

    role: str
    provider: str
    name: str


@dataclass(frozen=True)
class ModelPrice:
    """Token pricing in USD per 1,000,000 tokens for a model."""

    input_per_1m_usd: float
    output_per_1m_usd: float
    is_placeholder: bool = True
    note: str = "PLACEHOLDER - needs manual update from provider pricing page"

    def __post_init__(self) -> None:
        if self.input_per_1m_usd < 0 or self.output_per_1m_usd < 0:
            raise ValueError("Model token prices must be non-negative.")


@dataclass(frozen=True)
class ThresholdsConfig:
    """Routing, risk, and confidence thresholds."""

    router_confidence_min: float = 0.60
    acceptance_confidence: float = 0.78
    target_precision: float = 0.90
    max_escalations: int = 2
    retrieval_similarity_min: float = 0.35
    risk_threshold: float = 0.50

    def __post_init__(self) -> None:
        prob_fields = (
            ("router_confidence_min", self.router_confidence_min),
            ("acceptance_confidence", self.acceptance_confidence),
            ("target_precision", self.target_precision),
            ("retrieval_similarity_min", self.retrieval_similarity_min),
            ("risk_threshold", self.risk_threshold),
        )
        for field_name, value in prob_fields:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be between 0.0 and 1.0, got {value}.")
        if self.max_escalations < 0:
            raise ValueError(f"max_escalations must be >= 0, got {self.max_escalations}.")


@dataclass(frozen=True)
class BudgetConfig:
    """Default per-query cost and latency constraints."""

    max_cost_usd: float | None = 0.01
    max_latency_ms: int | None = 5000

    def __post_init__(self) -> None:
        if self.max_cost_usd is not None and self.max_cost_usd < 0:
            raise ValueError("max_cost_usd must be non-negative.")
        if self.max_latency_ms is not None and self.max_latency_ms < 0:
            raise ValueError("max_latency_ms must be non-negative.")


@dataclass(frozen=True)
class CacheConfig:
    """SQLite call cache and semantic cache settings."""

    db_path: Path = Path("data/neuroroute.db")
    semantic_ttl_seconds: int = 3600

    def __post_init__(self) -> None:
        if self.semantic_ttl_seconds < 0:
            raise ValueError("semantic_ttl_seconds must be non-negative.")


@dataclass(frozen=True)
class ClientConfig:
    """Provider client runtime settings (mock toggle, timeout, retries)."""

    use_mock: bool = False
    timeout_seconds: float = 30.0
    max_retries: int = 3
    backoff_base_seconds: float = 0.5

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0.")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if self.backoff_base_seconds < 0:
            raise ValueError("backoff_base_seconds must be >= 0.")


@dataclass(frozen=True)
class AppConfig:
    """Top-level NeuroRoute configuration (contains no API secrets)."""

    models: dict[str, ModelSpec] = field(default_factory=dict)
    prices: dict[str, ModelPrice] = field(default_factory=dict)
    thresholds: ThresholdsConfig = field(default_factory=ThresholdsConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    client: ClientConfig = field(default_factory=ClientConfig)

    def get_price(self, model_name: str) -> ModelPrice | None:
        """Return configured pricing for a model name, if present."""
        return self.prices.get(model_name)

    def has_placeholder_prices(self) -> bool:
        """Return True if any configured model price is still marked as placeholder."""
        return any(price.is_placeholder for price in self.prices.values())


def parse_env_file(env_path: Path | str) -> dict[str, str]:
    """Parse simple KEY=VALUE pairs from a dotenv file without mutating os.environ."""
    path = Path(env_path)
    if not path.is_file():
        return {}

    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            parsed[key] = value
    return parsed


def build_effective_env(
    env: Mapping[str, str] | None = None,
    env_file: Path | str | None = DEFAULT_ENV_PATH,
) -> dict[str, str]:
    """Merge optional .env values under explicit/process environment variables."""
    merged: dict[str, str] = {}
    if env_file is not None:
        merged.update(parse_env_file(env_file))
    source = os.environ if env is None else env
    merged.update({k: v for k, v in source.items() if v != ""})
    return merged


def get_api_key(
    provider: str,
    env: Mapping[str, str] | None = None,
    env_file: Path | str | None = DEFAULT_ENV_PATH,
) -> str | None:
    """Look up a provider API key from the environment without storing it in config."""
    env_var = _PROVIDER_API_KEY_VARS.get(provider.lower())
    if env_var is None:
        return None
    effective = build_effective_env(env=env, env_file=env_file)
    value = effective.get(env_var, "").strip()
    return value or None


def _read_yaml_mapping(config_path: Path) -> dict[str, Any]:
    """Load and validate that a YAML configuration file parses to a mapping."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at root of {config_path}.")
    return data


def _parse_models(raw_models: Mapping[str, Any], env: Mapping[str, str]) -> dict[str, ModelSpec]:
    """Parse model specs from YAML and apply NEUROROUTE_*_MODEL env overrides."""
    models: dict[str, ModelSpec] = {}
    for role, entry in raw_models.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"Model entry for '{role}' must be a mapping.")
        provider = str(entry.get("provider", "")).strip()
        name = str(entry.get("name", "")).strip()
        override_var = _MODEL_ENV_VARS.get(role)
        if override_var and env.get(override_var):
            name = env[override_var].strip()
        if not provider or not name:
            raise ValueError(f"Model '{role}' must define non-empty provider and name.")
        models[role] = ModelSpec(role=role, provider=provider, name=name)

    for role, env_var in _MODEL_ENV_VARS.items():
        if role not in models and env.get(env_var):
            default_provider = "local" if role == "embedding" else "groq"
            models[role] = ModelSpec(
                role=role,
                provider=default_provider,
                name=env[env_var].strip(),
            )
    return models


def _parse_prices(raw_prices: Mapping[str, Any]) -> dict[str, ModelPrice]:
    """Parse per-model pricing entries from YAML."""
    prices: dict[str, ModelPrice] = {}
    for model_name, entry in raw_prices.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"Price entry for '{model_name}' must be a mapping.")
        prices[model_name] = ModelPrice(
            input_per_1m_usd=float(entry.get("input_per_1m_usd", 0.0)),
            output_per_1m_usd=float(entry.get("output_per_1m_usd", 0.0)),
            is_placeholder=bool(entry.get("is_placeholder", True)),
            note=str(entry.get("note", "")),
        )
    return prices


def _parse_thresholds(raw_thresholds: Mapping[str, Any]) -> ThresholdsConfig:
    """Parse routing and confidence thresholds from YAML."""
    return ThresholdsConfig(
        router_confidence_min=float(raw_thresholds.get("router_confidence_min", 0.60)),
        acceptance_confidence=float(raw_thresholds.get("acceptance_confidence", 0.78)),
        target_precision=float(raw_thresholds.get("target_precision", 0.90)),
        max_escalations=int(raw_thresholds.get("max_escalations", 2)),
        retrieval_similarity_min=float(raw_thresholds.get("retrieval_similarity_min", 0.35)),
        risk_threshold=float(raw_thresholds.get("risk_threshold", 0.50)),
    )


def _parse_budget(raw_budget: Mapping[str, Any]) -> BudgetConfig:
    """Parse default budget constraints from YAML."""
    raw_cost = raw_budget.get("max_cost_usd", 0.01)
    raw_latency = raw_budget.get("max_latency_ms", 5000)
    return BudgetConfig(
        max_cost_usd=None if raw_cost is None else float(raw_cost),
        max_latency_ms=None if raw_latency is None else int(raw_latency),
    )


def _parse_cache(raw_cache: Mapping[str, Any], env: Mapping[str, str]) -> CacheConfig:
    """Parse cache settings from YAML and apply NEUROROUTE_DB_PATH override."""
    db_path_str = env.get("NEUROROUTE_DB_PATH") or str(raw_cache.get("db_path", "data/neuroroute.db"))
    return CacheConfig(
        db_path=Path(db_path_str),
        semantic_ttl_seconds=int(raw_cache.get("semantic_ttl_seconds", 3600)),
    )


def _parse_bool(raw_value: str) -> bool:
    """Parse common truthy/falsy environment strings."""
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean string: {raw_value!r}")


def _parse_client(raw_client: Mapping[str, Any], env: Mapping[str, str]) -> ClientConfig:
    """Parse client runtime settings from YAML and USE_MOCK env override."""
    use_mock = bool(raw_client.get("use_mock", False))
    env_mock = env.get("USE_MOCK") or env.get("NEUROROUTE_USE_MOCK")
    if env_mock is not None and env_mock.strip() != "":
        use_mock = _parse_bool(env_mock)

    return ClientConfig(
        use_mock=use_mock,
        timeout_seconds=float(raw_client.get("timeout_seconds", 30.0)),
        max_retries=int(raw_client.get("max_retries", 3)),
        backoff_base_seconds=float(raw_client.get("backoff_base_seconds", 0.5)),
    )


def load_config(
    config_path: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    env_file: Path | str | None = DEFAULT_ENV_PATH,
) -> AppConfig:
    """Load NeuroRoute configuration from YAML and environment variables."""
    effective_env = build_effective_env(env=env, env_file=env_file)
    resolved_path = Path(
        config_path
        or effective_env.get("NEUROROUTE_CONFIG_PATH")
        or DEFAULT_CONFIG_PATH
    )
    raw = _read_yaml_mapping(resolved_path)

    return AppConfig(
        models=_parse_models(raw.get("models") or {}, effective_env),
        prices=_parse_prices(raw.get("prices") or {}),
        thresholds=_parse_thresholds(raw.get("thresholds") or {}),
        budget=_parse_budget(raw.get("budget") or {}),
        cache=_parse_cache(raw.get("cache") or {}, effective_env),
        client=_parse_client(raw.get("client") or {}, effective_env),
    )
