# EuroTrip Agent — Development Guide

## Project and authoritative documentation

A FastAPI/Streamlit travel-planning prototype with a controlled multi-turn workflow, local Wikivoyage retrieval, OpenAI/Anthropic adapters, and optional MCP place resolution. This guide describes the published implementation at `f82408d`.

Read [README](README.md), [current architecture](docs/current_architecture.md), and [module boundaries](docs/directory_structure.md) before changing code. The architecture document defines the current planning and revision contracts. [MCP integration](docs/place_resolution.md) and [scenario evaluation](docs/scenario_evaluation.md) describe configuration and validation. `SPEC_V4.md` and `SPEC_V5.md` are historical design documents, not current implementation requirements.

## Module boundaries

- `backend/app/main.py`: FastAPI assembly and HTTP endpoints.
- `conversation/`: conversation state, field extraction, intent routing, and language presentation.
- `domain/`: shared schemas, normalization, and destination/place contracts.
- `planning/`: task preparation, destination analysis, generation, revision, validation, rendering, and version storage.
- `rag/`: local index retrieval, discovery, and retrieval research/reranking helpers.
- `tool_calling/`: tool schemas, registry, execution, and local transport estimates.
- `places/`: bounded place-resolution node, stdio MCP client/server, and Geoapify provider.
- `llm/`: provider adapters, prompts, and usage accounting.
- `runtime/`: execution budgets and trajectories.
- `legacy/`: earlier implementations and compatibility adapters; check callers before removal.
- `frontend/`, `scripts/`, `tests/`: Streamlit UI, indexing/evaluation tools, and regression tests.

Backend module paths above are relative to `backend/app/` unless a full path is given.

## Development conventions

- HTTP creation and revision use `planning/unified_planner.py`; preserve the shared workflow rather than introducing another independent planner.
- Keep stable day/activity/evidence IDs. Local revisions merge only affected scopes, preserve untouched records, and commit a new version only after validation.
- Keep canonical planning state separate from translated presentation. Revisions use canonical version snapshots.
- Take numerical costs and logistics from tools/data; leave unknown values unknown and make placeholders/fallbacks explicit.
- Validate registered tool inputs and MCP scope/results. Preserve shared run budgets and trajectory accounting for model/tool calls.
- Use explicit absolute Python imports. Keep shared contracts in `domain`, execution support in `runtime`, and business logic in its owning module.

## Testing and validation

With dependencies installed, run from the repository root:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p no:capture -q tests
python -m scripts.eval_scenarios --mode offline
python -m scripts.test_places --discover
```

Test fixtures disable real provider credentials and embedding downloads. Offline scenarios use synthetic evidence and rule fallbacks. MCP discovery uses a local SDK/subprocess handshake without external service calls. These commands do not establish live model quality or travel-fact correctness; record actual commands, code revision, and results when reporting validation.

Start the application with:

```bash
uvicorn backend.app.main:app --reload
streamlit run frontend/streamlit_app.py
```

## Safety and configuration constraints

- Keep real keys in ignored `.env` files. Configure only the selected provider's key/model; optional place resolution also requires Geoapify configuration. See [.env.example](.env.example).
- Real-provider smoke tests, live scenarios, and Geoapify queries may consume paid quota. Index building fetches external content and may download the embedding model; do not treat it as an offline check.
- Keep generated trajectories and evaluation reports private: they contain user messages and evidence despite credential-field redaction. Publish only reviewed, sanitized examples.
- Session and plan history are single-process memory; trajectories are diagnostics, not durable checkpoints. Do not describe this version as providing persistent execution recovery.
- Retrieval uses a prebuilt `.npz` index with vector search and a term-overlap fallback. SQLite, BM25/RRF hybrid retrieval, LangChain, global LangGraph, and multi-agent orchestration are not implemented in this version.
- MCP is implemented for bounded place resolution; local retrieval and simulated transport remain on the tool registry. Location records do not verify opening hours, bookings, or travel feasibility. External writes are not implemented.
- Run limits are cooperative admission controls, not hard CPU cancellation or a guaranteed monetary cap. Preserve source attribution and applicable license terms for retrieved content.
