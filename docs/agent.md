# Chat agent and Open WebUI

The agent uses LangGraph to run a bounded retrieval and tool-calling loop. It
accesses ontologies and external documents through the two MCP servers. Model
calls, including HyDE and embeddings, go through LiteLLM.

The Python application uses the LiteLLM SDK: `completion` for HyDE, `embedding`
for vectors and `acompletion` for the agent. Each call uses `litellm_proxy/<alias>`
and the configured proxy URL/key; upstream model IDs stay in the proxy YAML.
SDK transport retries are disabled so the proxy owns retry policy. Async SDK
connections are closed when the agent API shuts down.

## Start the chat interface

Fill in your existing local `.env` using [.env.example](../.env.example), then run:

```bash
docker compose config --quiet
docker compose up -d --build
docker compose ps
```

Open `http://localhost:3000`, create the initial Open WebUI account, select
`owl-agent`, and ask a question about the configured ontology. With the bundled
minimal ontology, try `What is the parent class of Computer?`.

The upstream chat model must support tool calling. The public `owl-agent` model
is our API endpoint; its underlying model is the `chat` alias configured in LiteLLM.
The default ontology is `ONTOLOGY_ID` from `.env`.

Open WebUI is configured to connect to `http://agent:8000/v1`. It stores chats and
its generated session secret in the `webui_data` volume. Automatic title, tag,
follow-up and autocomplete generation are disabled so background requests do not
trigger retrieval or web ingestion. Compose environment settings are reapplied at
startup rather than being overridden by saved connection settings.

## Request flow

1. Validate the text conversation and bind the request's ontology and workspace.
2. Connect to the MCP servers and discover the supported, allowlisted tools.
3. Ask Knowledge MCP to prepare an English query and hypothetical answer with the
   HyDE model. Pass both to OWL MCP in `vector` mode: two cosine searches, RRF,
   then a bounded graph traversal. BM25 is optional and disabled in this mode.
4. Ask the chat model whether to inspect entities, navigate relationships, search
   documents or run web search. Knowledge search also fuses query and HyDE vectors
   by default when configured. Execute tool calls through MCP.
   The initial document lookup searches the curated PDF library and reuses the
   prepared HyDE hypothesis. Generic web articles cannot crowd out research papers
   in this lookup. Focused follow-up research searches all sources and can use web
   fallback without spending the web budget on the broad initial question.
5. Supply structured observations and source IDs to the next model step.
6. Reserve the last model step for an answer without further tools. Render readable
   source references; retain versions in the structured API provenance only.

Web search writes extracted text into Qdrant. The agent must retrieve document
passages before citing those pages; search snippets and HyDE hypotheses do not
create source entries. If no supporting source was retrieved, the API returns an
insufficient-evidence response instead of the model's unsupported draft.

The corpus is English. The preparation model translates retrieval queries while
the answer model may respond in the user's language. Later vector ontology calls
also receive automatic HyDE preparation unless a hypothesis was already supplied;
preparation is cached per query within the request. If preparation fails, the
agent records a failed tool call and falls back to direct query retrieval with a
warning. If Knowledge MCP is disabled or the remaining tool budget cannot fit
preparation plus retrieval, only the direct vector channel is used.

The system prompt lives in `src/owl_rag/agent/prompt.txt`. It requests concise prose,
exact checks of ontology relationships, and separate evidence for separate methods.
By default the answer uses compact numbered citations and a readable reference list
with titles, links and PDF pages. Multiple passages from the same source page share
one reference. Hashes, internal IDs and other technical metadata are omitted.
Retrieved passages carry a `citation_id` alongside their vector point ID. The
renderer accepts source ranges such as `[S2-S6]` and `【S2‑S6】` before selecting
references, and removes model-written bibliography sections before adding its own.
Reference metadata passed to the model is limited to citation IDs, titles, types,
URLs / IRIs and pages, to avoid duplicating the full internal payload.
All generation calls use temperature 0 and seed 42, including the agent, retrieval
preparation and coverage checks. These settings improve repeatability but do not
guarantee identical results across provider or hardware changes.
Retrieval preparation and coverage checks use a 2,000-token
output budget, including any reasoning tokens used by the selected model. A
token-truncated response is rejected and direct retrieval remains the fallback.
An explicit request to omit sources disables the displayed citations and list.
Full provenance is retained in the API's structured `sources` field for inspection.

The source registry records actual tool results and removes unknown citation IDs.
This is provenance tracking,
not a proof that every model claim is semantically entailed by its citation.

## Limits and scope

| Setting | Default | Purpose |
| --- | --- | --- |
| `AGENT_MAX_STEPS` | 16 | Maximum chat-model calls, including the final answer |
| `AGENT_MAX_TOOL_CALLS` | 28 | Tool-attempt budget, including preparation, retrieval and rejected arguments |
| `AGENT_MAX_WEB_SEARCHES` | 1 | Web searches per user request; 0 disables ingestion through the agent |
| `AGENT_MAX_WEB_PAGES` | 3 | Maximum pages per web search |
| `AGENT_REQUEST_TIMEOUT` | 360 seconds | Total request deadline, including MCP connection setup |
| `AGENT_CALL_TIMEOUT` | 60 seconds | Model / MCP call timeout |
| `AGENT_TOOL_CHARS` | 16000 | Maximum serialized tool observation size |
| `AGENT_TOTAL_TOOL_CHARS` | 64000 | Total tool observation character budget |
| `AGENT_MAX_TOKENS` | 4000 | Maximum output tokens per chat-model call |
| `AGENT_RETRIEVAL_MODE` | vector | Ontology retrieval mode; query + HyDE vectors with RRF, no BM25 |

Per-call timeouts, character limits, token limits and retrieval mode can be set
for a host process. To override them in Docker, add the corresponding variables to
the agent's `environment` section in [compose.yaml](../compose.yaml). The common
step, tool, web, request and retrieval-mode settings are already forwarded from `.env`
by Compose. `AGENT_MAX_STEPS` counts answer-model iterations; HyDE generations happen
inside MCP tool calls and consume the tool-call and timeout budgets instead.
An empty assistant response without text or tool calls is retried once within the
same iteration and request deadline. This repeats only generation, not tool execution.
The retry adds a recovery instruction to the existing messages while preserving
temperature 0, seed 42 and tool restrictions. Identical seeded retries can reproduce
the same empty output; the original conversation and evidence are not mutated.
Empty responses with `length` or `content_filter` termination are not retried.
Each generation attempt records its finish reason and validation failures in Langfuse;
hidden reasoning is excluded. Grouped failures expose only their underlying exception
types, without provider exception text or credentials.

The model cannot override the selected `ontology_id` or `workspace` through tool
arguments. `workspace` is still a query filter, not per-user authorization. This
local deployment shares a default document workspace between WebUI conversations.
Arguments are validated with the MCP tool's JSON Schema before sending an RPC.
Validation also precedes automatic HyDE preparation and web-quota reservation.
An invalid enum returns its allowed values; an absent entity asks the model to
discover and copy an existing IRI. These failures are distinct from transport
errors and timeouts in `tool_trace`, using `error_type`. Provider error details
and credentials remain excluded from this feedback.
Malformed JSON and budget-blocked calls are also recorded in `tool_trace` and
Langfuse. A model turn may contain several tool calls: later calls blocked by an
exhausted budget remain visible in the log, but are never sent to MCP. Consequently,
the log can contain more entries than the number of budgeted attempts.
Graph state and MCP sessions are recreated per request; Open WebUI supplies chat
history. There is no server-side conversation checkpoint database yet.

## HTTP API

- `GET /health/live`: process liveness.
- `GET /health/ready`: MCP connectivity and tool discovery; makes no model calls.
- `GET /v1/models`: advertises `owl-agent`.
- `POST /v1/chat/completions`: runs the agent for a text conversation.

The `/v1` endpoints require a bearer key when `AGENT_API_KEY` is configured.
For local development it falls back to the proxy key; a separate `AGENT_API_KEY`
can be set without changing the upstream model credentials.

Example request body:

```json
{
  "model": "owl-agent",
  "messages": [{"role": "user", "content": "What is the parent of Computer?"}],
  "stream": false,
  "ontology_id": "demo",
  "workspace": "default"
}
```

Supported fields are `model`, plain-text `messages`, `stream`, `temperature`,
`n=1`, and the `ontology_id` / `workspace` extensions. The model defaults to
`owl-agent`. Client temperature values are accepted for compatibility but overridden
with 0; generation always uses seed 42. Embedding calls do not use sampling parameters.
A conversation may contain up to 80 messages, 16000 characters per
message and 64000 input characters in total. Client system messages are treated
as untrusted user context. Images, audio and client-defined tool execution are
outside this API subset. Output token limits are controlled by the server.

A non-streaming response includes the standard assistant message plus `sources`,
`tool_trace` and `model_steps`. Sources contain retained RDF evidence or retrieved
document passages. The tool trace contains execution status, not hidden reasoning.
No aggregate token-usage counter is reported in the chat response. When tracing is
enabled, answer-model generation usage is recorded in Langfuse. JSON responses and
the final SSE event also include an optional `trace_id` for lookup.

With `stream=true`, the API sends SSE keepalives while the agent works, then emits
the final grounded answer in chunks and terminates with `[DONE]`. Intermediate
drafts and provider tokens are not streamed. Stream failures are reported as an
in-band error frame; other failures use sanitized HTTP errors. Disconnecting a
stream cancels the request task and closes its MCP sessions.

PDF ingestion from the local manifest is implemented. Open WebUI attachments are
not ingested into this library automatically. Optional [Langfuse tracing](observability.md)
is implemented; automated factual evaluation is deferred.

## Host development

Start the MCP servers and LiteLLM, then run:

```bash
uv run --env-file .env owl-agent --port 8000
```

Use the host MCP URLs from `.env.example`. For a lexical-only OWL server, set
`AGENT_RETRIEVAL_MODE=lexical`. An empty `KNOWLEDGE_MCP_URL` disables that connection.
See [Docker setup](docker.md) and the [MCP tools](mcp-tools.md) for service details.
