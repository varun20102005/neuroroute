# NeuroRoute

Adaptive AI inference orchestration engine that constructs and executes task-specific computational pathways, evaluates calibrated confidence, and allocates models, retrieval, and verification tools under cost and latency constraints.

See [docs/PRD.md](docs/PRD.md) and [docs/TRD.md](docs/TRD.md) for full product and technical specifications.

## Setup (Python 3.11)

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Configure environment variables:

```bash
cp .env.example .env
```

Fill in `GROQ_API_KEY` (and `GEMINI_API_KEY` for independent verification) in `.env`. Never commit `.env` or API keys.

For offline testing without API keys, set `USE_MOCK=true` in `.env` or your shell environment.

3. Review `config.yaml`:

- Update model names if needed (or override via `NEUROROUTE_*_MODEL` env vars).
- Configure client settings (`use_mock`, `timeout_seconds`, `max_retries`, `backoff_base_seconds`).
- **Important:** Token prices in `config.yaml` are currently marked `is_placeholder: true` and **need manual update** from each provider's current pricing page before reporting any cost figures.

## Running Tests

```bash
pytest -v
```

## Implemented Modules

- `neuroroute/config.py`: Loads models, placeholder/configured pricing, thresholds, budget defaults, cache config, and `USE_MOCK` / client settings from `config.yaml` and env vars.
- `neuroroute/clients/`: Provider-agnostic `LLMClient` interface (`base.py`), `GroqClient` with retry/exponential backoff/timeout (`groq.py`), deterministic `MockClient` (`mock.py`), and `ProviderRouterClient` / `create_client` factory (`__init__.py`).
- `neuroroute/cache.py`: SQLite `DiskCallCache` keyed by SHA-256 of `(provider, model, prompt, temperature)` and `CachedLLMClient`.
- `neuroroute/tracker.py`: Per-call cost computation and SQLite logging for calls and TRD Section 5 query traces.

## Project Structure

- `neuroroute/`: Core Python package (`config.py`, `clients/`, `tracker.py`, `signals.py`, `router.py`, `retrieval.py`, `graph.py`, `tools.py`, `executor.py`, `confidence.py`, `pipeline.py`, `cache.py`).
- `eval/`: Benchmark dataset loaders, baselines, harness, and saved results in `eval/results/`.
- `app/`: Streamlit dashboard (`app/dashboard.py`).
- `tests/`: Pytest unit and integration tests.
- `docs/`: Product and technical requirements (`PRD.md`, `TRD.md`).
