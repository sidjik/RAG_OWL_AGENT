# Retrieval, Qdrant and HyDE

## Ontology lookup

OWL MCP does not create embeddings or use Qdrant. The local index contains named
RDF subjects and supports lexical lookup by full IRI, local name, labels and descriptions.
Anonymous nodes remain available through graph navigation rather than name search.
Our bundled ontology has no descriptive labels/comments, so embedding entity names
would provide little grounding. Vector/hybrid modes and the OWL hypothesis parameter
have been removed from the MCP and CLI interfaces.

The agent first uses document RAG to identify concrete technologies. It then calls
`search_entities(query="Qdrant")` to obtain an exact IRI and inspects its actual
relationships. A technology missing from the ontology can be recommended from
retrieved documents, but its ontology membership/relations must not be invented.

Lexical lookup uses BM25Plus with k1=1.2, b=0.75, delta=0 and bonuses for exact
IRI (8) or case-insensitive name/label (4) matches. Unicode tokenization preserves
CamelCase components. There is no translation or morphological analysis in this
local lookup. Ties are broken by full IRI; optional kind filters restrict categories.

## Document embeddings

PDF and web passages use a LiteLLM or Sentence Transformers encoder and Qdrant.
Query + HyDE results are combined using RRF; this mechanism is not used for OWL.
Vectors are normalized; empty, zero, non-finite or dimension-incompatible vectors
are rejected. Different encoder identifiers use separate collections. Changing the
model behind a proxy alias requires a new identifier and document reindexing.
Existing legacy `owl_entities_*` collections are unused and are not deleted automatically.

## Graph context

Search results provide seed entities. BFS follows outgoing and/or incoming edges,
including BNode resources, while preserving their identity as blank nodes. Triples
retain their orientation and term types. Deduplication and cycle protection keep
the queue bounded. Depth and count budgets are described in the
[MCP contract](mcp-tools.md). Traversal does not perform logical inference.

## External documents and HyDE

The local library contains 70 PDF papers; see [the library guide](../library/README.md).
The `research_knowledge` tool searches stored PDF/web chunks first. An LLM checks
whether those passages answer the query. If not, the tool calls Tavily, indexes
extracted page text and retrieves real passages again. Missing Tavily credentials
are reported without losing local results. This coverage judgment is a heuristic,
not a calibrated probability or correctness guarantee. Query-only and explicit
HyDE search tools remain available without automatic web writes.

If web ingestion succeeds but the refreshed search fails, the tool retains the
original local passages and reports a warning. Newly indexed pages are not treated
as retrieved evidence until a later search succeeds.

Knowledge MCP stores external documents separately from ontology entities.
Vector queries require a workspace and accept an optional source_type filter.
A search score represents similarity, not the reliability of an assertion.

`search_knowledge` uses both vector channels by default when `HYDE_MODEL` is
configured. `use_hyde=false` selects direct vectors alone. With no generator
configured, it also uses direct vectors and reports `hyde_used=false`.
`hyde_search` explicitly requires HyDE and uses the same two-channel RRF pipeline:

```text
question → English query ───────────→ encoder → Qdrant → ranked chunks A ─┐
         → hypothetical answer ────→ encoder → Qdrant → ranked chunks B ─┤
                                                                       ↓
                                                            RRF → actual chunks
```

An LLM prepares the English query and hypothesis in a single generation. Each
channel retrieves at least 50 candidates (or the requested limit if larger),
deduplicated by Qdrant point ID. Workspace and source-type filters apply to both
channels before ranking. The final limit is applied after fusion. Chunk results
retain their actual text and provenance, plus per-channel cosine `scores.query`
and `scores.hyde`, one-based `ranks`, and the final `scores.rrf` / `score`.
Equal final scores are ordered by point ID. Direct-only document search retains
its cosine score and reports `method=query_vector`.

Fused search reports `method=query_hyde_rrf`. The hypothesis is not indexed and is
returned with `hypothesis_is_evidence=false`. Only retrieved chunks can be cited.
The current implementation uses one hypothetical document, without averaging
multiple generations. Improved accuracy is not assumed: direct document vector / document HyDE
retrieval still needs comparison on an evaluation question set.
Method: [Gao et al., ACL 2023](https://aclanthology.org/2023.acl-long.99/).

Web search calls Tavily with include_answer=false and include_raw_content=text.
The adapter uses the official `tavily-python` SDK (`TavilyClient.search`), not a
handwritten HTTP request. Set `TAVILY_API_KEY` in the root `.env` and recreate
Knowledge MCP to enable actual web calls. The SDK key is separate from LiteLLM's
model-provider keys; the agent's web-call and page budgets still apply.
Extracted text is capped at 60,000 characters with an explicit truncation flag,
then split into chunks of up to 1200 characters with overlap of up to 150 characters.
Splitting uses LangChain's `RecursiveCharacterTextSplitter`, not a custom loop.
PDF index completeness also checks the chunker version, so replacing the splitter
invalidates the prior ingestion result while preserving the document's content hash.
URLs are canonicalized without fragments, and duplicates within one response are
skipped. URL + workspace + chunk_index produce a stable ID. Updates overwrite
chunks and remove any surplus chunks from the previous version. Replacement is
not a document-wide transaction and does not yet support multiple concurrent writers.
The stored SHA-256 covers the indexed text, not the original HTML bytes.

## Readable ontology citations

The bundled architecture ontology includes checked `rdfs:seeAlso` annotations.
OWL MCP exposes these as `documentation_urls` on entity results, search hits and
context seeds. The agent links an entity's readable name to related documentation,
while preserving its original IRI and asserted triples in source metadata.
Reserved example.org identifiers are never rendered as clickable ontology sources.
Documentation links are related material, not proof of our custom ontology axioms.

## What the model receives from web search

`knowledge/web.py` calls the official Tavily SDK with `search_depth="advanced"`,
`include_answer=False` and `include_raw_content="text"`. Tavily returns a URL,
title, search snippet and extracted page text. We do not forward complete HTML or
ask the answer model to visit URLs itself.

`KnowledgeService.web_search_and_index` indexes the extracted text, never just the
snippet or a Tavily-generated answer. Each page is capped at 60,000 characters,
split into approximately 1,200-character passages with 150-character overlap,
embedded and saved in Qdrant with URL, title, source type, version and timestamp.

`research_knowledge` first retrieves existing PDF/web passages and asks an LLM
whether up to five passages (2,000 characters each) contain sufficient evidence.
If not, and web is allowed/configured, it searches Tavily, indexes the extracted
text and searches Qdrant again. It returns actual stored passages and metadata.
The agent receives this structured result as a tool message, with passage text,
URL, title and citation ID; a URL alone is not the evidence. Tool results are
bounded by the agent's character budgets before being added to its model context.
A direct `web_search_and_index` call returns an ingestion report and snippets;
the agent must retrieve stored passages before treating them as answer evidence.
