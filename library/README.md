# Initial research library

This directory contains **30 downloaded English-language research papers** covering
RAG, graph retrieval, embeddings, vector search, agents and answer evaluation.
`papers.json` is the ingestion manifest; `catalog.json` records URLs, SHA-256,
file sizes, page counts and embedded PDF titles. PDFs are under `pdfs/`.
Versions are pinned in source URLs. These are original source documents, not
LLM-generated summaries. Titles and extraction can contain publisher formatting.

## Indexing

Compose runs `knowledge-init` before Knowledge MCP. It parses the PDFs with pypdf,
chunks each page, embeds the chunks through LiteLLM/Ollama and stores them in
Qdrant's external-knowledge collection in the `default` workspace. Metadata includes
document SHA-256 and one-based PDF page numbers. Empty pages are reported; OCR is
not provided. Re-running skips complete, unchanged document versions for the same
encoder. Initial indexing can take several minutes on CPU.

```bash
docker compose up -d --build
docker compose logs -f knowledge-init
```

`knowledge-init` exiting with status 0 is expected. If a PDF changes at the same
URL it is reindexed; surplus chunks are removed. Replacement is not transactional.
Changing the encoder requires a new model alias and reindexing.

## Local files and Git LFS

The actual PDF bytes have been downloaded locally. Git LFS setup, staging, commits
and publishing are left to the repository owner. Before adding the PDFs:

```bash
git lfs install
git lfs track 'library/pdfs/*.pdf'
git add .gitattributes library/
```

After cloning with LFS, run `git lfs pull` before starting the stack. LFS pointer
files cannot be indexed as PDFs. Downloads can be restored from the pinned URLs:

```bash
uv run knowledge-ingest --download-only
```

## Search and web fallback

The agent's default vector workflow retrieves ontology evidence and calls
`research_knowledge` for external documents. It retrieves local PDF/web passages
with query + HyDE vectors and RRF, asks the configured model whether those passages
answer the question, and uses Tavily if the evidence is insufficient. Actual page
text is stored in Qdrant, then retrieved again. Hypotheses and snippets are never
indexed as verified knowledge. The coverage check is a model judgment, not a
guarantee of correctness, and RRF scores alone do not determine sufficiency.

Set `TAVILY_API_KEY` in the local `.env` and recreate `knowledge-mcp` after adding it.
Without that key, research returns local evidence plus an explicit unavailable
status. The agent's web-call and page limits also apply to this combined tool.
Local passage retrieval remains available if optional HyDE generation fails.
