# Retrieval, Qdrant and HyDE

## Ontology entities

The index contains named subjects of the RDF graph. Each document includes the
IRI local name, rdfs:label, skos:prefLabel / altLabel, rdfs:comment, skos:definition
and DC/DCTerms description. Language tags are retained in the underlying triples.
Named objects without outgoing triples are not currently included in this index.

The agent defaults to `vector` mode. Qdrant runs two independent cosine searches:
one for the English question and one for a hypothetical answer (HyDE). Both ranked
candidate lists are combined using reciprocal rank fusion (RRF). BM25 and exact-name
bonuses do not participate in this mode. The OWL MCP server accepts the optional
`hypothesis` as input; it never calls a text-generation model itself. Without a
hypothesis, vector mode uses the question channel alone and reports `hyde_used=false`.

The agent obtains English query text and a hypothetical passage through Knowledge
MCP's `prepare_retrieval`, using the `HYDE_MODEL` alias in LiteLLM. Non-English user
questions are translated for retrieval; answers may still use the user's language.
Preparation extracts a concise semantic query and preserves domain identifiers
and substantive constraints. Instructions about tables, diagrams, citation format
and tool execution stay in the user request rather than the search query.
Preparation is cached per question within one agent request. If preparation fails,
the agent falls back to direct query retrieval and records a warning and failed tool call.

BM25 remains available in `lexical` and `hybrid` modes. Lexical
tokenization extracts Unicode words, applies case folding and adds CamelCase
components: VectorDatabase → vectordatabase, vector, database. It performs neither
translation nor morphological analysis. Queries receive the same processing;
CamelCase boundaries cannot be recovered from a word already supplied in lowercase.

BM25 uses rank-bm25 BM25Plus with k1=1.2, b=0.75 and delta=0.
A zero delta removes the baseline score for documents without matching terms;
positive IDF is useful for small ontologies. An exact full IRI match adds 8;
a case-insensitive exact local-name or label match adds 4, as a single bonus.

Qdrant retrieves neighbors within the same ontology and version, applying the
category filter before ranking. Up to 50 candidates from each channel are combined
through RRF: sum of 1/(60 + rank), with rank starting at 1. Candidates present in
both lists receive both contributions; duplicates within a list count once.
The final `vector` score is the RRF sum. `hybrid` additionally fuses BM25 and adds
the exact-match bonus. Raw cosine and BM25 values are not added together.
RRF combines rankings; it is not a separate cross-encoder reranker.

Ontology hits expose `scores.cosine`, `scores.hyde_cosine` and `scores.rrf` when
the corresponding channels matched. Non-positive cosine matches are discarded.
Ties in the final score are broken by full IRI. Candidate counts are bounded;
`total` refers to the returned
candidate list, not every possible neighbor in the graph.

Embeddings are produced by a LiteLLM or Sentence Transformers adapter, normalized
and stored in Qdrant. Empty vectors, zero vectors, non-finite values and incompatible
dimensions are rejected. Different model identifiers use different collections.
If the upstream model behind an alias changes, change the alias / model_id and
rebuild the index, even when the vector dimensions remain the same.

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
multiple generations. Improved accuracy is not assumed: direct vector / hybrid / HyDE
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
