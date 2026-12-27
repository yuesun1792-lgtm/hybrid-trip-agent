[English](README.md) | [简体中文](README.zh-CN.md)

# EuroTrip Agent

A travel-planning prototype combining multi-turn conversation, evidence-backed destination comparison, structured itineraries, and state-aware revisions. A controlled workflow connects model providers, local retrieval, and a bounded MCP place-resolution node, with validation before committing plan versions.

Built with **FastAPI, Pydantic, NumPy, OpenAI / Anthropic, MCP, and Streamlit**. This README describes the implementation at `f82408d`, with documentation and repository-hygiene updates.

## Key engineering features

| Feature | Implementation and evidence |
| --- | --- |
| Multi-turn planning | Shared creation/revision workflow; candidate overview before detailed research for selected destinations. [Scheduler](backend/app/planning/unified_planner.py) · [tests](tests/test_unified_planning.py) |
| Model integration | OpenAI Responses and Anthropic Messages adapters, usage accounting, typed outputs, and explicit fallbacks. [Adapter](backend/app/llm/llm.py) · [mocked SDK tests](tests/test_llm.py) |
| Retrieval and knowledge access | English Wikivoyage section chunks in a local `.npz` index, cosine vector retrieval, destination filtering, and a term-overlap fallback when embeddings are unavailable. [Retrieval](backend/app/rag/knowledge.py) · [index builder](scripts/build_index.py) |
| Bounded MCP tools | Native model tool calls through a local stdio MCP client/server to Geoapify search and details. Tool allowlists, schema checks, scope checks, and call limits constrain execution. [Node](backend/app/places/place_resolution.py) · [client](backend/app/places/places_mcp_client.py) · [tests](tests/test_place_resolution.py) |
| Structured plans and revisions | Stable day/activity/evidence IDs, scoped replacement, preservation constraints, validation, and optimistic version checks. [Revision](backend/app/planning/revision.py) · [validator](backend/app/planning/plan_validation.py) · [version store](backend/app/planning/plan_store.py) |
| Execution tracing and budgets | JSON/JSONL trajectories, tool/model usage, errors, deadlines, call limits, and output-token reservations. [Runtime](backend/app/runtime/execution.py) · [tracing](backend/app/runtime/trajectory.py) · [tests](tests/test_trajectory.py) |

## Architecture

```mermaid
flowchart TD
    UI[Streamlit] --> API[FastAPI chat and plan APIs]
    API --> State[Conversation state and task preparation]
    State --> Planner[Unified planning and revision workflow]
    Planner --> RAG[Local Wikivoyage retrieval]
    Planner --> LLM[OpenAI or Anthropic adapter]
    Planner --> Places[Optional bounded place node]
    Places --> MCP[Local stdio MCP server]
    MCP --> Geo[Geoapify search and details]
    Planner --> Validate[Validate and commit plan version]
    Validate --> Store[In-memory plan store]
    Validate --> UI
    Planner --> Trace[Execution budgets and JSON trajectories]
```

Creation and revision share analysis, generation, and validation. Canonical planning state is separate from multilingual presentation. Local retrieval and simulated transport use the tool registry; MCP is implemented for optional place resolution, rather than every tool.

## Quick start

Use Python 3.12, matching the previously tracked development environment. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
uvicorn backend.app.main:app --reload
```

In another terminal:

```bash
source .venv/bin/activate
streamlit run frontend/streamlit_app.py
```

API: `http://127.0.0.1:8000`; interactive docs: `/docs`.

- Select `LLM_PROVIDER=openai` or `anthropic` in `.env`. Set the selected provider's key and model: `OPENAI_API_KEY` / `OPENAI_MODEL` or `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL`. OpenAI requires an explicit model available to your account.
- Without a configured key, the workflow returns explicit fallback content and placeholders marked `needs_verification`; this is not real model-generated travel advice.
- Optional place resolution requires `ENABLE_PLACE_RESOLUTION=true` and `GEOAPIFY_API_KEY`, alongside the selected model configuration. Real model and geographic calls may consume paid quota. See [MCP setup](docs/place_resolution.md).
- Run bounds include `RUN_TIMEOUT_SECONDS`, `RUN_MAX_LLM_CALLS`, `RUN_MAX_TOOL_CALLS`, and `RUN_MAX_OUTPUT_TOKENS`. See [.env.example](.env.example) for defaults and network settings.

To build the knowledge index separately:

```bash
python scripts/build_index.py
```

This fetches Wikivoyage content and downloads the embedding model when needed; it is not an offline smoke test. The generated `data/knowledge_index.npz` is ignored. Retrieval returns no corpus results until an index exists. Source URLs are retained for attribution; the builder identifies Wikivoyage content as CC BY-SA. Preserve applicable attribution and license terms when redistributing content.

## Example conversation and itinerary revision

Submit an initial request (configured models may incur API charges):

```bash
curl -sS http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"计划三日巴黎游 美食 文化 时尚"}'
```

Use the returned `conversation_id` for a follow-up, such as “第二天下午换成购物，晚餐保留”. The workflow can ask for missing information before producing a plan. For precise targeting after a plan exists, use IDs and versions from the response:

```json
{
  "conversation_id": "existing-conversation-id",
  "message": "Replace the selected activity",
  "expected_plan_version": 1,
  "revision": {
    "base_plan_id": "existing-plan-id",
    "base_version": 1,
    "changes": [
      {
        "action": "replace",
        "activity_ids": ["existing-activity-id"],
        "category": "shopping",
        "requirements": "Keep the afternoon light"
      }
    ],
    "preserve_activity_ids": ["existing-dinner-id"]
  }
}
```

Replace example IDs and version numbers with actual values and send to `POST /chat`. Unaffected activities are retained; a valid revision commits a new version. Stale versions return `409`, invalid plans `422`, and exhausted run budgets `503`. Read canonical plans with `GET /plans/{plan_id}` or `?version=1`. `POST /plan` also accepts structured trip requests; see `/docs` for the schema.

## Testing and evaluation

With dependencies already installed, offline checks are:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p no:capture -q tests
python -m scripts.eval_scenarios --mode offline
python -m scripts.test_places --discover
```

Test fixtures disable real provider credentials and embedding downloads. Offline scenarios use synthetic evidence and rule fallbacks; MCP discovery performs a local SDK/subprocess handshake without external service calls. These validate behavior and protocol integration, not live travel facts or model quality. No current test-pass count or performance improvement is asserted here.

For a separately built corpus, `python scripts/eval_retrieval.py --k 5` reports destination recall by query difficulty; it may load/download an embedding model. [Scenario fixtures](evals/scenarios/core.json) and the [evaluation guide](docs/scenario_evaluation.md) document multi-turn assertions. Live scripts require credentials and may be billable; offline results do not establish live-service success.

## Technical documentation

- [Current architecture and revision contracts](docs/current_architecture.md)
- [Place resolution, configuration, and verification](docs/place_resolution.md)
- [MCP walkthrough](docs/mcp_walkthrough.md)
- [Scenario evaluation](docs/scenario_evaluation.md)
- [Directory map](docs/directory_structure.md)

[V4 design](SPEC_V4.md) and [V5 design](SPEC_V5.md) are historical background, not current implementation contracts. The legacy Anthropic-only agent is not the HTTP planning entry point.

## Current limitations

- Conversation and plan versions are stored in single-process memory; restarts lose history and multiple workers do not share state. Persisted trajectories are diagnostics, not execution recovery.
- Retrieval uses a prebuilt local index. SQLite knowledge storage, BM25/RRF hybrid retrieval, and LangChain integration are not part of this version. Global LangGraph and multi-agent orchestration are not implemented.
- Transport and curated cost estimates are not real-time prices or schedules. Unknown logistics remain unknown; structure and citation checks do not prove factual entailment, opening hours, booking availability, or travel feasibility.
- MCP enriches a bounded number of new activities with provider-backed location records. Unresolved places remain explicit; place records do not make an activity factually confirmed. External writes and booking are not implemented.
- Budgets are cooperative admission limits, not hard CPU cancellation or a guaranteed monetary ceiling. Translation can require an additional model call.
- Trajectories contain user messages and evidence even though credential fields are redacted. Keep `.env`, generated traces, and evaluation outputs private; publish only reviewed, sanitized examples.
