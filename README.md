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
- `neuroroute/signals.py`: Lexical, numeric/operator, reasoning, document-reference, local sentence-transformer embedding, retrieval similarity signal, and `RiskGate` (medical, legal, financial, irreversible actions).
- `neuroroute/router.py`: Cold-start rule labeller, scikit-learn `LogisticRegression` Stage 1 classifier (`train()`), and Stage 2 small-LLM JSON fallback logged as router overhead.
- `neuroroute/retrieval.py`: Document folder loader, overlapping word chunker, local embeddings, and persisted numpy cosine-similarity index (`Retriever`).
- `neuroroute/tools.py`: AST-restricted `safe_calculate`, `math_recompute_check`, claim-level `check_grounding`, and `verify_with_llm`.
- `neuroroute/graph.py`: 10-node library (`DEFAULT_NODE_SPECS`), 8 DAG pathway templates, and budget-aware `GraphPlanner` returning chosen graph plus rejected candidates and reasons.
- `neuroroute/executor.py`: `GraphExecutor` running independent DAG nodes concurrently via `ThreadPoolExecutor` and producing TRD Section 5 traces.
- `eval/build_retrieval_index.py`: CLI script to build a retrieval index from `eval/data/squad_subset.json` (or any SQuAD-format JSON file).

## Building the SQuAD Retrieval Index

```bash
python -m eval.build_retrieval_index --input eval/data/squad_subset.json --output data/squad_index
```

Add `--offline-hash` to build deterministically without loading `sentence-transformers`.

## Project Structure

- `neuroroute/`: Core Python package (`config.py`, `clients/`, `tracker.py`, `signals.py`, `router.py`, `retrieval.py`, `graph.py`, `tools.py`, `executor.py`, `confidence.py`, `pipeline.py`, `cache.py`).
- `eval/`: Benchmark dataset loaders, baselines, harness, and saved results in `eval/results/`.
- `app/`: Streamlit dashboard (`app/dashboard.py`).
- `tests/`: Pytest unit and integration tests.
- `docs/`: Product and technical requirements (`PRD.md`, `TRD.md`).
