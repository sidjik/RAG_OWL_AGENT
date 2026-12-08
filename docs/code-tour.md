# Reading the Python implementation

The package is split into `ontology`, `knowledge`, `agent` and `common` subpackages.
Ontology and knowledge services depend on shared adapters in `common`; they do not
import the agent. The agent accesses both services over MCP. Package `__init__.py`
files deliberately avoid eager imports or service startup.

Console commands (`owl-inspect`, `owl-mcp`, `knowledge-mcp`, `knowledge-ingest` and
`owl-agent`) keep their names; their targets are defined in `pyproject.toml`.

1. `src/owl_rag/ontology/graph.py`: a file becomes an RDFLib Graph, with IRI,
   BNode and Literal kept as distinct types. Start with `Ontology.load`,
   `parents`, `children` and the corresponding tests in `tests/test_ontology.py`.
2. `common/models.py`: RDF terms are converted to JSON while preserving language and datatype.
3. `ontology/search.py`: named subjects become a local lexical index for IRI/name/label
   lookup. There are no ontology embeddings; `common/fusion.py` is used only for documents.
4. `common/vector_store.py`: a document encoder produces vectors, and Qdrant stores them with
   metadata. A mandatory scope restricts each query.
5. `ontology/context.py`: a BFS queue, cycle protection, depth limits and count budgets.
6. `ontology/service.py`: selects a specific ontology and returns results with source metadata.
7. `ontology/cli.py` and `ontology/server.py`: two adapters for the same operations, exposed
   through a local CLI and MCP.
8. `knowledge/service.py`: handles external documents separately. `prepare_retrieval`
   generates an English query and synthetic hypothesis. `search` and `hyde_search`
   fuse both dense rankings; `web_search_and_index` explicitly adds actual page text.
9. `common/providers.py`: `litellm.completion` generates HyDE text and `litellm.embedding`
   produces vectors. `proxy_options` supplies `litellm_proxy/<alias>`, the proxy URL,
   proxy key and timeout. `agent/runner.py` uses `litellm.acompletion` for async tool calling.
   No model request URLs, authorization headers or response JSON are built by hand.
   `knowledge/web.py` uses the official `TavilyClient.search` SDK method, with extracted
   page text requested for indexing. Tests do not require real paid APIs.

Start with `uv run owl-inspect examples/ontologies/minimal.owl --entity Computer`.
Then follow the call through the CLI and service down to RDFLib.

`Protocol` describes the methods expected from an adapter, `dataclass` stores data,
and Pydantic validates parameters and JSON models. Keep full `URIRef` identifiers:
the same local name can occur in different IRI namespaces.

10. `agent/settings.py`: service URLs, model aliases and request budgets.
11. `agent/mcp.py`: discovers tools, adds server prefixes and binds each request's
    ontology and workspace before calling the MCP SDK.
12. `agent/runner.py`: the LangGraph retrieval / model / tool loop, bounded observations
    and source provenance. Start with `AgentRunner.run` and `Sources.collect`.
13. `agent/api.py`: text chat validation, bearer authentication, model listing,
    JSON completions and SSE delivery for Open WebUI.
14. `common/observability.py`: optional official Langfuse SDK observations. The request
    span is the parent of MCP tools and model generations; content capture is optional.

Standard chunking uses LangChain's `RecursiveCharacterTextSplitter`. The RRF
adapter delegates score calculation to Qdrant Client. See [SDK usage](sdk-usage.md)
for the division between library behavior and project-specific rules.

Agent coverage is in `tests/test_agent.py`, `tests/test_agent_api.py` and
`tests/test_agent_http.py`. The HTTP test starts real local services and a
controlled model endpoint, without paid API calls.
