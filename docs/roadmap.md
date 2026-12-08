# Iterations toward a demonstrable project

## 1. Python retrieval and MCP — implemented

- RDFLib: RDF/XML, Turtle, N-Triples, source provenance and versions.
- Document query + HyDE vectors and RRF; separate lexical OWL lookup and bounded graph traversal.
- OWL MCP and a separate Knowledge MCP.
- HyDE as query expansion without storing the hypothesis as knowledge.
- Web search with indexing of extracted pages and metadata.
- CLI, Compose for LiteLLM, Qdrant and MCP, `.env.example`, and tests without paid APIs.

Acceptance criterion: an MCP client retrieves supporting RDF triples and actual
documents. Reindexing a URL creates no duplicate chunks, and query scopes keep
sources isolated.

## 2. Agent and user workflow — implemented; live integration exercised

- LangGraph ReAct through LiteLLM, with tool discovery from both MCP servers.
- Limits on steps, timeouts, web page counts and result sizes.
- Treat external text as data and retain source provenance in answers.
- FastAPI: compatible chat API and streaming responses for Open WebUI.
- Add Open WebUI and the agent to Compose; verify question → tools → answer.

Implemented: scoped MCP discovery, a bounded LangGraph loop, source references,
authenticated text chat API, SSE delivery and Open WebUI wiring in Compose.
Tests cover real MCP sessions, HTTP transports and a controlled model endpoint.
Configured live providers have been exercised for chat, embeddings, HyDE and Tavily.
These checks establish integration, not factual correctness of arbitrary answers.

Acceptance criterion: users receive cited answers and a clear indication when
supporting sources are insufficient. Document research precedes concrete OWL name
lookups; coverage checks trigger web enrichment when more sources are needed.

## 3. PDFs and the paper library — implemented; quality evaluation deferred

- pypdf, text per page and chunk metadata with title / URL / page.
- Ingestion and reindexing of papers from the [reading list](paper-library.md).
- A shared external-knowledge vector database with pdf / web filters.
- Retrieval of specific passages and verifiable citations in agent answers.

Acceptance criterion: questions about methods find supporting paper passages with
page references.

## 4. Tracing and project delivery — implemented

- Official Langfuse SDK: agent requests, MCP tools, model generations and token usage.
- Local Langfuse in the main Compose stack with generated credentials and project initialization.
- [Demonstration commands and presentation scenario](demo.md), architecture and limitations.
- [SDK usage review](sdk-usage.md): standard chunking and RRF delegated to libraries.

## Deferred from this delivery scope

Automated factual verification of generated architectures and systematic retrieval
quality evaluation were explicitly deferred. The source registry proves that a
reference came from retrieval, not that every attached claim is entailed by it.
Cross-ontology evaluation and document retrieval / HyDE comparisons are not claimed as done.

Timing depends on model access, embedding hardware and delivery requirements.
A reasoner and full OWL semantic support are outside this MVP.
