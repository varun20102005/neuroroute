"""Provider-agnostic LLM client wrappers and factory."""

from __future__ import annotations

from typing import Mapping

from neuroroute.clients.base import ClientError, GenerationResult, LLMClient, retry_with_backoff
from neuroroute.clients.groq import GroqClient
from neuroroute.clients.mock import MockClient
from neuroroute.config import AppConfig


class ProviderRouterClient:
    """Dispatches generate() calls to the configured provider per model_key."""

    def __init__(
        self,
        config: AppConfig,
        providers: Mapping[str, LLMClient],
    ) -> None:
        self._config = config
        self._providers = dict(providers)

    def register_provider(self, provider_name: str, client: LLMClient) -> None:
        """Register or replace a provider client at runtime."""
        self._providers[provider_name] = client

    def _client_for_model_key(self, model_key: str) -> LLMClient:
        spec = self._config.models.get(model_key)
        if spec is None:
            raise ValueError(f"Unknown model_key: {model_key!r}")
        client = self._providers.get(spec.provider)
        if client is None:
            raise ClientError(
                f"No client registered for provider {spec.provider!r} (model_key={model_key!r}).",
                retryable=False,
            )
        return client

    def generate(
        self,
        prompt: str,
        model_key: str = "small",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> GenerationResult:
        """Generate text using the provider configured for model_key."""
        client = self._client_for_model_key(model_key)
        return client.generate(
            prompt=prompt,
            model_key=model_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )


def create_client(
    config: AppConfig,
    *,
    extra_providers: Mapping[str, LLMClient] | None = None,
) -> LLMClient:
    """Create the active LLM client (MockClient when use_mock=True, else provider router)."""
    if config.client.use_mock:
        return MockClient(config)

    providers: dict[str, LLMClient] = {
        "groq": GroqClient(config),
    }
    if extra_providers:
        providers.update(extra_providers)
    return ProviderRouterClient(config, providers)


__all__ = [
    "ClientError",
    "GenerationResult",
    "GroqClient",
    "LLMClient",
    "MockClient",
    "ProviderRouterClient",
    "create_client",
    "retry_with_backoff",
]
