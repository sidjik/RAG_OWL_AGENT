# Langfuse tracing

The optional local deployment uses the official Langfuse Python SDK and a
self-hosted Langfuse instance. Open WebUI stays on port **3000**; Langfuse uses
**3001**. No Langfuse Cloud account is required for this setup.

## Start locally

Keep the existing model and Tavily credentials in the root `.env`, then run:

```bash
uv sync --locked
uv run python scripts/setup_observability.py
docker compose config --quiet
docker compose up -d --build
uv run python scripts/demo.py check
```

The setup script generates credentials only when a value is missing. It preserves
existing credentials, restricts `.env` permissions and never prints secrets. It
enables `compose.observability.yaml` using `COMPOSE_FILE` in `.env`, so subsequent
`docker compose` commands use both Compose files automatically. If you already
have a custom `COMPOSE_FILE`, add `compose.observability.yaml` to that list yourself.

Open <http://localhost:3001>. Log in with `LANGFUSE_ADMIN_EMAIL` and
`LANGFUSE_ADMIN_PASSWORD` from your local `.env`. The organization, demo project
and matching API keys are initialized automatically. An existing user's password
is not changed by initialization; do not regenerate credentials for an existing
deployment expecting them to replace its stored keys.

The stack includes Langfuse web/worker, PostgreSQL, ClickHouse, Redis and MinIO.
Only the UI and the media endpoint bind host ports, both on localhost. Databases
remain inside Docker. Volumes retain traces and account settings across restarts.
The first start downloads several additional images and initializes databases.

## What a trace contains

Each agent request creates an `owl-agent` root observation with:

- ontology/workspace, final status, model steps, source count and tool-call count;
- child MCP tool observations, including HyDE preparation and retrieval calls;
- child `agent-model` generations with the model alias and provider token usage;
- timings and sanitized error classifications.

Tool inputs show prepared arguments after automatic query/HyDE preparation and
page-limit clamping. The original user request remains in the root input. Model
generation inputs include messages, tool definitions and generation parameters;
they exclude API keys and connection credentials. Tool status messages distinguish
invalid arguments, missing entities, transport failures and timeouts. Root
metadata includes the number of tool errors, even if the model completes an answer.

HyDE, embeddings and Tavily execute in separate MCP services. Their duration is
included in the corresponding MCP span; they are not separate provider generation
spans with token accounting in this integration. The agent API returns `trace_id`
in its JSON response and final SSE event. The demo client prints it for lookup in
Langfuse. Open WebUI does not automatically display this extra API field.

Text capture is **off by default**. Timings, names, token counts and status remain
available, but questions, retrieved passages and answers are omitted. To inspect
actual inputs and outputs locally, set:

```dotenv
LANGFUSE_CAPTURE_CONTENT=true
```

Then recreate the agent:

```bash
docker compose up -d --no-deps agent
```

This records the supplied model context and visible responses. Hidden reasoning
and provider credentials are not supplied to the tracing SDK. Error events contain
the exception class rather than raw upstream error text. Treat captured document
and conversation content as part of the local trace database.

## Demonstrate a trace

```bash
uv run python scripts/demo.py chat
```

Open the `OWL GraphRAG Demo` project, then **Tracing** and the latest `owl-agent`
trace. Expand its tools and model generations. With content capture disabled,
empty input/output panels are expected. SDK export and worker ingestion are
asynchronous, so wait a few seconds and refresh after a completed request.

You can also read the stored observations through the official SDK:

```bash
uv run python scripts/demo.py trace --trace-id YOUR_TRACE_ID
```

This uses Observations API v2, supported by the local Langfuse v4 data model;
the legacy trace-read endpoint is not used.

For a host Python process, `.env` supplies `http://localhost:3001`. Inside Docker,
the agent uses `http://langfuse-web:3000`. To use Langfuse Cloud instead, supply its
project keys and base URL to the process; the same SDK instrumentation applies.
Do not enable the local Compose override for a cloud-only configuration.

To start the base application without tracing, explicitly select the base file:

```bash
docker compose -f compose.yaml up -d --no-deps agent
```

Remove `COMPOSE_FILE` from `.env` and set `LANGFUSE_TRACING_ENABLED=false` for future
host commands if you no longer want tracing. Avoid deleting Docker volumes unless
you intend to erase stored data.

## Troubleshooting

```bash
docker compose ps
docker compose logs --tail 50 langfuse-web langfuse-worker
docker compose logs --tail 50 agent
```

If the UI opens but no traces arrive, check that the agent was recreated, both
project keys match the initialized project, and the worker is running. If the
initialization variables are changed after the first start, existing accounts
and project credentials are not automatically replaced. Export failures are
logged by the SDK and do not require the agent to wait for trace ingestion.

Deployment follows the official [Docker Compose reference](https://github.com/langfuse/langfuse/blob/main/docker-compose.yml),
[headless initialization](https://langfuse.com/self-hosting/administration/headless-initialization)
and [Python instrumentation documentation](https://langfuse.com/docs/observability/sdk/instrumentation).
