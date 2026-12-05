# SDK usage review

This project uses library implementations for provider transport, RDF parsing,
MCP, PDF extraction and standard retrieval primitives. The remaining custom code
implements project-specific scope, provenance and request limits.

| Responsibility | Implementation |
| --- | --- |
| OWL/RDF parsing and graph queries | RDFLib `Graph.parse`, `triples`, `objects`, `subjects` |
| MCP server, discovery, sessions and transport | Official MCP Python SDK |
| Chat, HyDE and embeddings through the proxy | LiteLLM `acompletion`, `completion`, `embedding` |
| Web search and extracted page text | Official `TavilyClient.search` |
| PDF page text | pypdf `PdfReader` / `extract_text` |
| Document chunking | LangChain `RecursiveCharacterTextSplitter` |
| Reciprocal rank fusion | Qdrant Client `hybrid.fusion.reciprocal_rank_fusion` |
| Vector writes, search, filters and deletion | Official Qdrant Client |
| Optional lexical scoring | `rank_bm25.BM25Plus` |
| Agent state transitions | LangGraph `StateGraph` |
| Tracing and export | Langfuse Python SDK observations |
| Demonstration chat client | Official OpenAI SDK against our compatible API |
| Local configuration generation | `python-dotenv` and Python `secrets` |

The RRF adapter retains per-channel scores/ranks for diagnostics, removes duplicate
IDs and applies stable tie ordering. Qdrant computes the fusion scores. Its
zero-based position convention is adapted to preserve the project's existing
one-based `k=60` behavior. Candidate scopes remain enforced before fusion.

The splitter uses a maximum of 1,200 characters and up to 150 overlapping
characters, not token counts. PDF metadata records the chunker version; unchanged
PDFs from a previous splitter are reindexed once. The content hash continues to
refer to the original document bytes. Replacing a URL also removes surplus old
chunks after a successful upsert.

Custom code remains for bounded graph traversal, ontology-aware entity documents,
workspace/ontology filters, citation numbering, factual source provenance, tool
budgets and our compatible chat API's response shape. These are application rules,
not substitutes for provider SDK functions. The SSE endpoint delivers the final
answer after retrieval; it does not pretend to stream intermediate model tokens.

Langfuse observations call the SDK context manager. A small wrapper makes tracing
optional, controls text capture and records sanitized exception classes instead of
exporting raw provider errors. No custom trace-export HTTP client is implemented.
