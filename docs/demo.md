# Project demonstration

This walkthrough demonstrates the implemented MVP. It is not a retrieval benchmark
or a claim that every generated architecture is correct. A typical presentation
can take 8–12 minutes after the stack and library are ready.

## Prepare before the presentation

1. Install Docker Compose and `uv`; keep provider keys in the local `.env`.
2. Configure the `chat` alias in `deploy/litellm/config.yaml`. It must support tools.
   Embeddings use the local Ollama model through the `embeddings` alias.
3. Select `ONTOLOGY_PATH`, `ONTOLOGY_FORMAT` and `ONTOLOGY_ID` in `.env`. For the
   AI architecture examples below, use the existing `assignment_1.owl` ontology
   and `ONTOLOGY_ID=ai-architecture`. The bundled minimal ontology is smaller and
   does not contain those architecture entities.
4. Keep all 70 manifest PDFs in `library/pdfs/`. On a clone using Git LFS, run
   `git lfs pull` before starting. LFS pointer files are not PDFs.
5. Configure Langfuse and start the stack:

```bash
uv sync --locked
uv run python scripts/setup_observability.py
docker compose config --quiet
docker compose up -d --build
docker compose ps -a
uv run python scripts/demo.py check
```

Wait for `ollama-init` and `knowledge-init` to exit with code **0**. These are
one-shot jobs; that status is expected. `knowledge-init` indexes the PDF library
and skips complete documents on later starts. A changed chunker version triggers
reindexing even if a PDF's original bytes are unchanged. After the SDK splitter
upgrade, allow the library to be indexed once again.

Open WebUI at <http://localhost:3000> and select `owl-agent`. Open Langfuse at
<http://localhost:3001> with the credentials stored in `.env`. Keep these two tabs
ready. Enable `LANGFUSE_CAPTURE_CONTENT=true` and recreate the agent if you want
to show input/output panels; metadata-only traces are the default.

## 1. Show the architecture

Use the diagram in the [README](../README.md#target-architecture). Explain:

- RDFLib stores asserted ontology triples and OWL lookup is lexical. Qdrant stores
  PDF/web document chunks only. Document research identifies technologies first;
  the agent then checks their concrete names and relationships in OWL.
- OWL MCP exposes graph navigation independently of the agent. Knowledge MCP
  exposes PDF/web retrieval and optional web ingestion.
- LiteLLM owns upstream model configuration; the agent sees model aliases.
- The agent combines tool results into a cited answer. Langfuse records its steps.

## 2. Inspect ontology facts directly

```bash
uv run python scripts/demo.py ontology
```

With `ai-architecture`, this inspects `DurableDocumentIngestion_vector`. Show its
explicit types, `hasRole` and `candidateTechnology` statements. With the bundled
`demo` ontology, it inspects `Computer`. For another ontology, pass `--iri` with an
existing full IRI. This step calls MCP directly and does not call the answer LLM.

In WebUI, ask a narrow question:

> Which technologies are explicitly listed as candidates for
> DurableDocumentIngestion_vector? Give only the asserted candidates and cite the ontology.

Check against the direct MCP result. The example.org links identify ontology
resources; they are IRIs, not necessarily browsable documentation pages.

## 3. Retrieve a paper, then ask for an explanation

```bash
uv run python scripts/demo.py papers
uv run python scripts/demo.py chat
```

The first command searches stored PDF chunks directly and prints titles, URLs,
page numbers and short passages. The second uses the compatible chat API through
the official OpenAI SDK. Its default question asks for a short HyDE explanation
with a reference to the original paper; it also prints the request's trace ID.

In WebUI you can use:

> What does HyDE generate, and why is its generated text not reliable evidence?
> Explain briefly using the original paper.

Show that source links lead to retrieved papers, while the hypothetical HyDE
text itself is not stored or cited as knowledge.

## 4. Show web ingestion and reuse

This command makes one Tavily search and writes extracted page text to Qdrant:

```bash
uv run python scripts/demo.py web --question "Qdrant documentation reciprocal rank fusion"
```

The command prints the indexed source and chunk count, then performs two local
reads without making a second Tavily request. This demonstrates persistent reuse
independently of whether the answer model chooses web search on a particular turn.
The query must return actual extractable text; a page without text is skipped.
Tavily and cloud LLM calls consume provider quota.

The agent also has `research_knowledge`: local retrieval, a model-based coverage
check, and optional web search plus indexing when evidence is judged insufficient.
Do not describe the coverage verdict as a calibrated probability.

## 5. Inspect a trace

Open the latest `owl-agent` trace in Langfuse. Show the initial retrieval tools,
any follow-up MCP calls, model generations, time spent, token counts and completion
status. Use the trace ID printed by the CLI to identify the exact request. Direct
MCP demo steps create their own `demo-*` traces, not `owl-agent` traces.

## Optional architecture proposal

> Propose a compact RAG architecture for English PDFs using local embeddings,
> Qdrant, original-query retrieval plus HyDE, RRF and a cloud LLM. Include web
> search that saves extracted pages for reuse. Separate verified ontology facts
> from your design recommendations. Keep the answer under 400 words.

This is an illustrative generation task. The current model can still invent
relationships or misattribute a paper. Present it as a proposal to inspect, not
an automatically validated architecture. Factual verification and systematic
retrieval evaluation are deferred from this delivery scope.

## Presentation outline

| Slide | Main point | What to show |
| --- | --- | --- |
| 1 | Natural-language access to ontologies and technical sources | Problem and MVP scope |
| 2 | Independent services connected through MCP | README architecture diagram |
| 3 | Ontology facts retain their RDF structure | Direct MCP entity inspection |
| 4 | English PDFs and query + HyDE retrieval | Stored passage, page citation, short answer |
| 5 | Web knowledge is persisted and reused | One web request, two local reads |
| 6 | The tool loop is observable | Langfuse trace, durations and token usage |
| 7 | Scope and limitations | No reasoner, no factual guarantee, no OCR |

## If a provider is unavailable

Use `demo.py check` to identify the failing service. Direct ontology inspection
still requires the running MCP server; PDF vector retrieval requires the embedding
endpoint but does not require answer generation. If cloud chat is unavailable,
show these direct tool steps and explain that the generation stage is unavailable.
Do not present a cached or manually written answer as a live model response.

Normal restarts preserve Qdrant, Ollama, WebUI and Langfuse volumes. Do not use
`docker compose down -v` before a demonstration.
