# OWL GraphRAG: Python, MCP and AI Agent

A system for answering natural-language questions about OWL ontologies and technical
sources. The ontology provides evidence for structure and relationships; papers and
web pages help explain methods. Answers should cite the data actually retrieved.

The implementation is written in Python. Source code lives in `src/owl_rag/`.

## Project status

| Capability | Status |
| --- | --- |
| RDF/XML, Turtle and N-Triples through RDFLib | Implemented |
| Multiple ontologies, explicit `ontology_id`, file SHA-256 | Implemented; files are selected at startup |
| Named classes, parents/children, incoming/outgoing triples | Implemented |
| BM25 and search by IRI, local name, labels and descriptions | Implemented |
| Query + HyDE vector retrieval, combined through RRF | Implemented; default agent mode; requires embeddings and a HyDE model |
| Optional BM25 + vector hybrid mode | Implemented; BM25 is not required for vector retrieval |
| Bounded graph traversal that preserves anonymous expressions | Implemented |
| OWL MCP over stdio and Streamable HTTP | Implemented |
| Knowledge MCP: vector search, HyDE, web search and indexing | Implemented; external calls require provider configuration |
| PDF ingestion and page references | Implemented; 70 local papers, page citations and idempotent startup indexing |
| LiteLLM, Qdrant and both MCP servers in Compose | Implemented; configured through a local `.env` |
| LangGraph ReAct agent and chat API | Implemented; bounded MCP tool loop and source provenance |
| Open WebUI in Compose | Configured; connects to the agent API |
| Langfuse request / MCP / model tracing | Implemented; optional local Compose deployment |
| Demonstration commands and presentation walkthrough | Implemented; see docs/demo.md |
| Automated factual verification and systematic quality evaluation | Deferred from this delivery scope |
| Reasoner, consistency checking and full OWL 2 DL support | Outside the current MVP |

The MVP includes a chat agent, Open WebUI, optional local Langfuse and a
[demonstration walkthrough](docs/demo.md). Provider credentials are required for
live use. Generated architectures are proposals, not automatically verified facts.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).
Run commands from the repository root.

```bash
uv sync --locked
uv run owl-inspect examples/ontologies/minimal.owl
uv run owl-inspect examples/ontologies/minimal.owl --entity Hardware
uv run owl-inspect examples/ontologies/search.owl --query "vector database"
uv run owl-inspect examples/ontologies/minimal.owl --query Computer --context --depth 2
uv run pytest -q
uv run ruff check src tests
```

Install the Git hook to run checks before committing:

```bash
uv run pre-commit install
uv run pre-commit run --all-files
```

Checks include secret and private-key detection, blocking local `.env` files,
Ruff, MyPy, Bandit and Hadolint. See the [development guide](docs/development.md).

The CLI returns JSON. Replace the path to inspect your own ontology; `.owl`
defaults to RDF/XML. For a file containing Turtle, pass `--format turtle`.

Start OWL MCP over stdio without an LLM or Qdrant:

```bash
uv run owl-mcp --ontology demo=examples/ontologies/minimal.owl
```

For HTTP and multiple ontologies:

```bash
uv run owl-mcp --transport streamable-http --port 8001 \
  --ontology demo=examples/ontologies/minimal.owl \
  --ontology ai=examples/ontologies/search.owl
```

Endpoint: `http://127.0.0.1:8001/mcp`. The server expects an MCP client;
opening this URL in a browser does not test its tools.

## Technology stack

| Area | Library / service | Rationale |
| --- | --- | --- |
| RDF / OWL | [RDFLib](https://rdflib.readthedocs.io/en/latest/) | RDF graphs, common syntaxes, URIRef / BNode / Literal |
| MCP | [Official Python SDK, 1.x branch](https://github.com/modelcontextprotocol/python-sdk/tree/v1.x) | Typed tools, stdio and Streamable HTTP; version pinned in the lock file |
| Optional text search | [rank-bm25](https://github.com/dorianbrown/rank_bm25) | Lexical fallback and optional hybrid mode |
| Vector database | [Qdrant](https://qdrant.tech/documentation/) and `qdrant-client` | Storage, cosine search, source and version filters |
| Embeddings | LiteLLM SDK or [Sentence Transformers](https://sbert.net/) | Replaceable encoder; local models are an optional dependency |
| HyDE + RRF | LLM through LiteLLM + Qdrant | Fuse question-vector and hypothetical-answer-vector rankings |
| Web search | [Official Tavily Python SDK](https://docs.tavily.com/sdk/python/reference) | Search results and extracted page text, indexed in Qdrant |
| Agent | [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) | Controlled tool-calling loop with a step limit |
| API / UI | FastAPI and Open WebUI | HTTP interface for conversations with the agent |
| PDF | [pypdf](https://pypdf.readthedocs.io/) | Text per page and verifiable references; OCR is separate |
| Validation | pytest, Ruff | Graph behavior, retrieval, Qdrant and the MCP protocol |

`uv.lock` pins dependencies. Lexical search and basic navigation require neither
large model downloads nor API keys.

## Target architecture

```mermaid
flowchart TB
    user[User] --> ui[Open WebUI]
    ui --> agent[Python Agent / LangGraph]
    agent --> llm[LiteLLM / LLM Providers]
    agent --> owl[OWL MCP / Python]
    agent --> knowledge[Knowledge MCP / Python]
    owl -.-> lexical[BM25 / optional]
    owl --> traversal[RDF graph traversal]
    owl --> entities[Qdrant / ontology entities]
    files[OWL / Turtle / N-Triples] --> owl
    knowledge --> chunks[Qdrant / external documents]
    knowledge --> hyde[HyDE / synthetic query text]
    hyde --> llm
    hyde --> expansion[English query + hypothetical passage]
    expansion --> owl
    expansion --> chunks
    knowledge --> web[Tavily / page extraction]
    web --> chunks
    pdf[PDF library / 70 papers] --> chunks
    agent --> traces[Langfuse / optional local tracing]
```

OWL MCP is independent of the agent, LangGraph and text-generation models.
It accepts query and optional synthetic hypothesis text and performs vector
retrieval with RRF; hypothesis generation happens outside this server.
Knowledge MCP contains tools that
require external models and web search. The agent accesses both servers via MCP.

### What Qdrant stores

- `owl_entities_<model hash>`: textual representations of named subjects,
  filtered by `ontology_id`, `version` and `kinds`. RDFLib holds the RDF graph itself.
- `knowledge_chunks_<model hash>`: web page and PDF chunks,
  filtered by `workspace`, `source_type` and `document_id`.
- Each collection is tied to an encoder identifier, and vector dimensions are checked.
  Changing a model or its version requires a new identifier and reindexing.
- Web chunks retain the URL, title, SHA-256 of the indexed text, retrieval time,
  original search query and chunk index.

`workspace` isolates document queries but does not provide authorization.
The current Compose setup is intended for local development and binds ports to localhost.

## Qdrant, embeddings and research tools

The repository includes [compose.yaml](compose.yaml), [.env.example](.env.example)
and the [LiteLLM configuration](deploy/litellm/config.yaml). Set upstream model IDs
and optional provider endpoints in that YAML file. Add provider keys and a Tavily
key to your local `.env`. See the
[Docker setup guide](docs/docker.md) for detailed instructions.

```bash
docker compose config --quiet
docker compose up -d --build
docker compose ps
```

This starts Ollama, LiteLLM, Qdrant, both MCP servers, the agent and Open WebUI.
A one-shot `ollama-init` job downloads `embeddinggemma:300m` before LiteLLM starts;
model files persist in a Docker volume. The default Ollama deployment uses CPU.
The chat model is exposed
as `chat`, and the embedding model as `embeddings`. HyDE uses `chat`.
Open `http://localhost:3000`, create an Open WebUI account, select `owl-agent`,
and ask a question. See the [agent guide](docs/agent.md) for API details and limits.

To add local Langfuse at `http://localhost:3001`:

```bash
uv run python scripts/setup_observability.py
docker compose up -d --build
uv run python scripts/demo.py check
```

The setup script generates credentials in local `.env` and enables the additional
Compose file. See [tracing setup](docs/observability.md) for login details, text
capture and deployment scope, and [the demo](docs/demo.md) for the presentation.

LiteLLM API: `http://localhost:4000/v1`, OWL MCP: `http://localhost:8001/mcp`,
Knowledge MCP: `http://localhost:8002/mcp`, agent API: `http://localhost:8000/v1`.
Compose supplies internal service URLs
automatically. LiteLLM receives provider keys; MCP services receive the proxy key.

Load `.env` explicitly when running Python commands on the host:

```bash
uv run --env-file .env owl-inspect examples/ontologies/search.owl \
  --query "semantic retrieval" --mode vector
```

This CLI example uses direct query vectors. Add `--hypothesis "..."` to fuse a
second dense channel. The agent prepares HyDE automatically through Knowledge MCP;
the CLI and OWL MCP do not generate hypotheses themselves.

Creating a vector index calls the embedding API. Knowledge MCP starts without
`TAVILY_API_KEY`, but its web search tool then reports a configuration error.
HyDE generation and web search may incur charges from their respective providers.

To use a local encoder, configure it explicitly:

```bash
uv sync --locked --extra semantic
export EMBEDDING_BACKEND=sentence-transformers
export EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

Sentence Transformers downloads the model on first use. Evaluate the embedding
model on the English corpus and representative English retrieval queries;
non-English questions are translated by the LLM. Vector availability alone does not
establish retrieval quality.

## Query processing flow

1. The agent validates the question and binds the selected ontology and workspace.
2. Knowledge MCP uses the HyDE model through LiteLLM to prepare an English query
   and a hypothetical answer. These are two separate search inputs, not evidence.
3. OWL MCP retrieves candidates for each embedding independently, fuses both
   rankings through RRF, and requests a bounded fragment of the asserted graph through
   `retrieve_context`. The agent defaults to `vector` mode, with no BM25,
   then uses additional MCP calls to inspect entities and relationships as needed.
4. To explain methods, it calls `search_knowledge`, which also combines direct
   query and HyDE vectors through RRF when configured. Returned passages retain
   their actual source text. BM25 is an optional ontology search mode.
5. When the knowledge base lacks sources, it calls `web_search_and_index`. Tavily
   finds pages; extracted text is chunked and stored in Qdrant for subsequent searches.
6. The agent produces an answer with readable numbered references. Full provenance
   remains in structured API fields. Synthetic HyDE text is never source evidence.
7. When enabled, Langfuse records agent, tool and model observations. Questions and
   answer text are recorded only if content capture is explicitly enabled.

If HyDE preparation is unavailable, initial ontology retrieval falls back to direct
query vectors and records the failure. Direct vector retrieval is also available
for documents with `use_hyde=false`. See [retrieval details](docs/search.md).

HyDE expands a search query; it does not verify factual accuracy. The method is
presented in the [paper by Gao et al.](https://aclanthology.org/2023.acl-long.99/).

Web search results do not become OWL axioms. Pages remain external, unverified
sources. Search snippets and provider-generated answers are not stored as full
page text. Pages without extracted text are skipped with an explanation.

## OWL support boundaries

- Supported input formats are **RDF/XML, Turtle and N-Triples**. OWL/XML,
  Manchester Syntax and Functional Syntax are not supported. A file extension
  does not determine its actual syntax.
- RDF triples retain IRIs, blank nodes, literals, datatypes and languages.
  RDFLib may normalize the lexical form of typed literals; document versions
  are computed from the original bytes.
- `list_classes` returns explicit `rdf:type owl:Class` declarations. Search also
  recognizes explicitly declared `rdfs:Class` subjects. The `individual` filter
  requires an explicit `owl:NamedIndividual`; type inference is not implemented.
- Parents and children are direct named `rdfs:subClassOf` relationships.
- Anonymous restrictions remain accessible as connected RDF triples. Returning
  those triples does not imply full semantic interpretation of an OWL expression.
- `owl:imports` is preserved, but imported documents are not fetched automatically.
- No reasoner is connected. `A subClassOf B` and `B subClassOf C` do not add a new
  `A subClassOf C` triple. Traversal preserves asserted statements.
- A missing assertion does not imply that it is false: OWL uses the open-world
  assumption. Full OWL 2 DL / Full and EL / QL / RL profile support is not claimed.

Traversal is bounded by depth 0–4, resource node count and statement count.
Literals remain in statements but are not expanded. RDF/RDFS/OWL/XSD/SKOS vocabulary
nodes are included as terminal nodes so a shared `owl:Class` does not connect every
class into the context. Reaching the depth limit defines the requested traversal
scope; it does not establish answer completeness. Exhausting a count budget sets
`truncated=true` and reports the reason. Blank-node labels are scoped to the current
graph load.

## Repository structure and code tour

The bundled [architecture ontology](ontologies/README.md) includes checked external
documentation links. RDF identifiers remain stable; user-facing sources link to
related documentation instead of placeholder example.org websites.

```text
src/owl_rag/
  ontology/             # OWL graph operations and ontology MCP
    graph.py            # RDF loading, named classes and direct graph operations
    search.py           # Entity retrieval: vector, BM25 and hybrid modes
    context.py          # Bounded BFS over RDF
    service.py          # Ontology registry and operations
    server.py           # OWL MCP entrypoint
    cli.py              # Local inspection without an agent
  knowledge/            # PDF and web document knowledge
    service.py          # HyDE, coverage checks, retrieval and web indexing
    server.py           # Knowledge MCP entrypoint
    papers.py           # PDF extraction and page-aware indexing
    ingest.py           # Curated PDF download and ingestion command
    web.py              # Tavily SDK adapter and source URLs
  agent/                # Chat application
    runner.py           # LangGraph tool loop, budgets and source registry
    mcp.py              # MCP client, discovery, validation and scope binding
    api.py              # Chat API and SSE responses
    settings.py         # Agent endpoints and request budgets
    citations.py        # Citation normalization and source-section handling
    prompt.txt          # System prompt, packaged alongside runner.py
  common/               # Shared adapters and data models
    models.py           # JSON RDF terms, search options and source provenance
    config.py           # Environment-based adapter construction
    providers.py        # LiteLLM SDK calls through the proxy
    embeddings.py       # Encoder interface and optional local encoder
    vector_store.py     # Qdrant, vectors and filters
    fusion.py           # RRF over independent candidate rankings
    observability.py    # Optional Langfuse SDK tracing
```

See the [code tour](docs/code-tour.md), [MCP contract](docs/mcp-tools.md),
[retrieval guide](docs/search.md), [PDF library](docs/paper-library.md) and
[development roadmap](docs/roadmap.md). The [SDK usage review](docs/sdk-usage.md)
explains which behavior is delegated to libraries and which rules are project code.

## Validation and current limitations

Tests use real RDFLib, Qdrant Client in local mode and stdio MCP. Models and HTTP
APIs are replaced with controlled test adapters; paid APIs are not called without
keys. The agent is also tested over actual HTTP MCP transports with a controlled model
endpoint. These tests validate integration rather than real-provider quality,
embedding relevance, HyDE accuracy or factual entailment of model answers.

URL updates are idempotent by chunk identifier. After a successful write, surplus
chunks from a longer previous version are removed. Updating multiple chunks is not
a single transaction; the current setup assumes one Knowledge MCP writer. Older
ontology versions may remain in Qdrant, but searches filter by the active version.
Old-index cleanup, authorization, ingestion queues and automatic web source refresh
are not implemented yet.

`make demo`, `make test` and `make lint` are shortcuts for the Python commands.
