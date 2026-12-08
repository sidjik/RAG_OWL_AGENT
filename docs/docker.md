# Running the infrastructure with a local .env

Requires Docker Engine and Docker Compose 2.20.3+. The main file is
[compose.yaml](../compose.yaml) at the repository root. The previous
`deploy/compose.yaml` path remains available as a wrapper using `include`.

Local Langfuse is included in the main Compose file. Credential generation and
automatic project initialization are described in
[observability.md](observability.md). A presentation walkthrough and CLI commands
are in [demo.md](demo.md).

If port 4000 is occupied, set `LITELLM_PORT=4001` and
`LITELLM_BASE_URL=http://localhost:4001/v1` in local `.env`. Docker services continue
to use `http://litellm:4000/v1` internally; no upstream model configuration changes.

## Settings to fill in

Copy the required settings from [.env.example](../.env.example) into your `.env`.
If the file already exists, extend it while preserving existing keys.
Replace the example's key placeholders with your own values. Ollama and the local
`embeddinggemma:300m` embedding model are already configured. In
[deploy/litellm/config.yaml](../deploy/litellm/config.yaml), configure the
chat model with your provider/model ID. The chat model
must support tool calling. Set an optional `api_base` there for custom endpoints.

| Variable | Value |
| --- | --- |
| `LITELLM_MASTER_KEY` | A key you choose for access to the local proxy, such as `sk-` followed by a random string |
| `CHAT_API_KEY` | Chat provider API key; `none` is usually suitable for a local API without authentication |
| `EMBEDDING_API_KEY` | Leave empty for the bundled local Ollama model; used only if switching to a provider requiring a key |
| `OLLAMA_KEEP_ALIVE` | Idle model retention, default `5m`; `0` unloads after each request |
| `TAVILY_API_KEY` | Tavily key; the server starts without it, but web search reports missing configuration |
| `ONTOLOGY_PATH` | File path relative to the repository root, or an absolute path |
| `ONTOLOGY_ID` | Ontology identifier in MCP; defaults to `demo` |
| `ONTOLOGY_FORMAT` | `xml`, `turtle` or `nt`; defaults to `xml` |

Upstream models are configured in LiteLLM. The
[proxy configuration](../deploy/litellm/config.yaml) defines two public aliases:

- `chat`: set its `litellm_params.model` to the actual chat model; used by the agent and HyDE;
- `embeddings`: defaults to `ollama/embeddinggemma:300m` at `http://ollama:11434`;
  used for indexing and retrieval without an upstream API key.

Model IDs and provider endpoints belong in the proxy YAML. API keys remain
`os.environ/CHAT_API_KEY` and `os.environ/EMBEDDING_API_KEY` references, loaded from `.env`.
The application continues to use the public aliases when an upstream model changes.

### Bundled Ollama

`ollama` runs inside the Compose network. `ollama-init` waits for its healthcheck,
then uses the official Ollama CLI to pull `embeddinggemma:300m`. LiteLLM starts only
after this job exits successfully; the MCP servers start after LiteLLM is ready.
The first start downloads the model. Model files persist in `ollama_data`, so later
starts reuse them. An exited `ollama-init` container with status 0 is expected.

If changing embedding models, update both the LiteLLM alias and the `ollama-init`
pull command. On the host, the Ollama API is bound to `127.0.0.1:11434`. Stop any
separate Ollama process using that port before starting Compose.

The default deployment uses CPU and requires no GPU runtime. For NVIDIA GPU use,
install NVIDIA Container Toolkit and add a Compose override:

```yaml
services:
  ollama:
    gpus: all
```

This GPU override requires Compose 2.30+; the base stack keeps its existing minimum.
See the [official Ollama Docker guide](https://docs.ollama.com/docker).

### Public HTTPS with Caddy

For a server deployment, the optional [compose.caddy.yaml](../compose.caddy.yaml)
adds Caddy as the public HTTPS entrypoint. Point DNS A/AAAA records for
`CHAT_DOMAIN` and `LANGFUSE_DOMAIN` at the server, allow inbound TCP ports 80 and
443 (and optionally UDP 443), then set these values in the server's `.env`:

```dotenv
CHAT_DOMAIN=chat.example.com
LANGFUSE_DOMAIN=langfuse.example.com
```

Start the base stack together with the Caddy override from the repository root:

```bash
docker compose -f compose.yaml -f compose.caddy.yaml config --quiet
docker compose -f compose.yaml -f compose.caddy.yaml up -d --build
```

Caddy obtains and renews TLS certificates automatically. Open WebUI is served at
`https://chat.example.com` and Langfuse at `https://langfuse.example.com`. Keep
the existing `.env` credentials on the server. Other services remain bound to
localhost as in the base Compose file; only Caddy publishes public ports.

LiteLLM's `provider/model-id` format, `api_key`, `api_base` and `os.environ/NAME`
references are described in the
[official documentation](https://docs.litellm.ai/docs/proxy/configs).
If a provider needs additional settings, such as an API version or credentials file,
add them to its `litellm_params` block.

For a model server running on the same computer, use
`http://host.docker.internal:PORT/v1` from Docker. This host alias is already
configured for LiteLLM. Inside a container, `localhost` refers to that container.

## Start the services

`knowledge-init` indexes the 70 local PDFs in `library/pdfs/` before Knowledge MCP
starts. With Git LFS, run `git lfs pull` before starting the stack. The first CPU
indexing run may take several minutes; `docker compose logs -f knowledge-init`
shows completed papers. Subsequent runs skip unchanged, complete document versions.
An exit status of 0 is expected. See [the library guide](../library/README.md).

From the repository root, after filling in `.env`:

```bash
uv run python scripts/setup_observability.py
docker compose config --quiet
docker compose up -d --build
docker compose ps
docker compose logs --tail=80 litellm owl-mcp knowledge-mcp agent open-webui
```

If the required `LITELLM_MASTER_KEY` is missing, Compose identifies the variable
to fill in. Upstream model IDs are read directly from the mounted LiteLLM YAML.
`config --quiet` validates the configuration without printing keys.

| Service | Address from the host |
| --- | --- |
| Ollama API | `http://localhost:11434` |
| LiteLLM API | `http://localhost:4000/v1` |
| LiteLLM readiness probe | `http://localhost:4000/health/readiness` |
| Qdrant | `http://localhost:6333` |
| OWL MCP | `http://localhost:8001/mcp` |
| Knowledge MCP | `http://localhost:8002/mcp` |
| Agent API | `http://localhost:8000/v1` |
| Open WebUI | `http://localhost:3000` |
| Langfuse | `http://localhost:3001` |

MCP containers use `http://litellm:4000/v1` and `http://qdrant:6333` internally;
Compose supplies these addresses. The example's `LITELLM_BASE_URL` and `QDRANT_URL`
are for Python commands running on the host. For local Python commands,
`LITELLM_API_KEY` falls back to `LITELLM_MASTER_KEY`. Compose passes the key explicitly.

LiteLLM receives upstream provider keys, and Knowledge MCP receives the Tavily key.
MCP services receive the proxy key rather than model-provider keys. Local development
uses the master key; user virtual keys and database-backed model management are not
configured here.

OWL MCP loads RDF and builds a local lexical index; it needs no provider keys,
embeddings or Qdrant. Knowledge MCP and PDF ingestion use embeddings through
LiteLLM. A healthy proxy does not prove that upstream model calls succeed.

LiteLLM runs without PostgreSQL: models are configured in YAML rather than through
the Admin UI. Its image is pinned to the official
[v1.106.6 release](https://github.com/BerriAI/litellm/releases/tag/v1.106.6).

## Check from the host

```bash
curl --fail http://localhost:4000/health/readiness
uv run --env-file .env owl-inspect examples/ontologies/search.owl \
  --query VectorDatabase
```

The second command performs local lexical lookup without model calls. MCP endpoints are intended for
an MCP client or Inspector. Open WebUI is available at `http://localhost:3000`. Create the initial account,
select `owl-agent` and ask about the configured ontology. The API also supports
text chat clients directly; see the [agent guide](agent.md).

## Update settings and stop services

After changing a model, endpoint or key, recreate the dependent containers:

```bash
docker compose up -d --force-recreate litellm owl-mcp knowledge-mcp agent open-webui
docker compose down
```

When changing the embedding model, remove the old index or use a new vector-space
identifier. The client currently identifies the encoder by proxy address and alias:
replacing the upstream behind `embeddings` requires reindexing even when dimensions
are unchanged. The OWL index is rebuilt at startup; web documents need to be ingested
again. Automatic migration of existing vectors is a separate future step.

Qdrant retains data in the `qdrant_data` named volume after `docker compose down`.
Ollama retains downloaded models in `ollama_data`.
Reuse the same `.env` for subsequent starts.

## Agent and UI settings

The agent uses LiteLLM's `chat` alias. Open WebUI connects to the agent API,
so all retrieval and tool execution goes through LangGraph. Set `AGENT_API_KEY`
for a separate client credential; otherwise local development uses the proxy key.
`ONTOLOGY_ID` selects the ontology used by WebUI requests. Step, tool and web
budgets are described in the [agent guide](agent.md).

The agent readiness probe waits for the MCP servers to expose their tools. The
UI starts after the agent is ready. Upstream chat quality and model availability
are checked by actual requests, not by the readiness probe.

WebUI chats and its automatically generated session key are retained in the
`webui_data` volume. You can set `WEBUI_SECRET_KEY` explicitly in `.env`; keep
it stable across container recreation. Background title, tag, follow-up and
autocomplete generation are disabled. Connections are configured by Compose.
