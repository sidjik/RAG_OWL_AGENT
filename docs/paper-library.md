# PDF paper library

The library contains 70 locally downloaded English-language research papers about
RAG, graph retrieval, vector indexes, embeddings, agents, computer vision, speech,
document understanding, anomaly detection, forecasting and tabular learning.
See [the library guide](../library/README.md), [manifest](../library/papers.json)
and [catalog with SHA-256 and page counts](../library/catalog.json).

Compose runs `knowledge-init` before Knowledge MCP starts. The job uses pypdf to
extract text per page, embeds chunks through LiteLLM and stores actual source text
with document version, URL and one-based PDF page number in Qdrant. Complete,
unchanged document versions are skipped on subsequent starts. Model changes require
reindexing. Scanned PDFs need OCR, which is not implemented. Open WebUI attachments
are not automatically imported into this manifest.

Ontology assertions and paper statements remain separate sources. A paper's
explanation does not become an OWL axiom, and graph traversal is not inference.
PDF text, web text and titles are untrusted data rather than agent instructions.

`research_knowledge` retrieves stored passages first, checks whether they support
the question with the configured LLM, and falls back to Tavily when necessary.
Extracted web page text is saved in Qdrant and retrieved again before citation.
The coverage judgment is heuristic and requires evaluation; topical similarity
or an RRF score alone is not proof that a question can be answered.

Set `TAVILY_API_KEY` in the local `.env` to enable web fallback. Without it the
agent still searches local papers and reports the missing web capability.
Git LFS setup and publication of the local PDF files are left to the repository
owner; see the library guide for commands.
