# Initial research library

This directory contains **70 downloaded English-language research papers** covering
RAG, graph retrieval, embeddings, vector search, agents, computer vision, speech,
document understanding, anomaly detection, time-series forecasting and tabular learning.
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

## Expanded subject coverage

The 40-paper expansion complements the original 30 retrieval/agent papers:

| Area | Added PDFs | Examples |
|---|---:|---|
| Computer vision | 10 | YOLO, Faster/Mask R-CNN, DETR, SAM, Grounding DINO, CLIP |
| Speech recognition and synthesis | 7 | Whisper, wav2vec 2.0, HuBERT, Conformer, Tacotron 2, VITS |
| Industrial visual anomaly detection | 2 | PatchCore, PaDiM |
| Time series and sensor analysis | 7 | Anomaly Transformer, TimesNet, PatchTST, Informer, TS2Vec |
| Tabular learning | 3 | XGBoost, TabNet, FT-Transformer |
| Graph learning | 3 | GraphSAGE, GCN, GAT |
| PDF/document understanding and OCR | 4 | Donut, LayoutLM, LayoutLMv3, TrOCR |
| Efficient fine-tuning and inference | 4 | LoRA, QLoRA, FlashAttention, PagedAttention |

All new URLs pin an arXiv version. The manifest contains the local file path and
paper title; the catalog records SHA-256, byte length and page count. The 70 PDFs
total 1,167 pages and approximately 164 MiB on disk.
