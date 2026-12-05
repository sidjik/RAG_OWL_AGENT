"""Application operations shared by the CLI and MCP; explicit ontology selection."""

from rdflib import RDF, URIRef

from owl_rag.common.models import ContextOptions, Direction, Kind, SearchMode, describe_statement
from owl_rag.common.vector_store import VectorStore
from owl_rag.ontology.context import graph_context
from owl_rag.ontology.graph import Ontology, parse_iri, parse_node, sorted_triples
from owl_rag.ontology.search import EntityIndex, entity_kinds


def page(items: list, offset: int, limit: int) -> dict:
    if offset < 0 or not 1 <= limit <= 500:
        raise ValueError("offset must be non-negative; limit must be between 1 and 500")
    end = min(offset + limit, len(items))
    return {
        "items": items[offset:end],
        "total": len(items),
        "offset": offset,
        "limit": limit,
        "next_offset": end if end < len(items) else None,
    }


class OntologyService:
    def __init__(self, ontologies: list[Ontology], vector_store: VectorStore | None = None):
        if not ontologies:
            raise ValueError("At least one ontology is required")
        self.documents: dict[str, Ontology] = {}
        self.indices: dict[str, EntityIndex] = {}
        for ontology in ontologies:
            identifier = ontology.source.ontology_id
            if identifier in self.documents:
                raise ValueError(f"Duplicate ontology_id: {identifier}")
            self.documents[identifier] = ontology
            self.indices[identifier] = EntityIndex(
                ontology.graph,
                vector_store,
                {"ontology_id": identifier, "version": ontology.source.version},
            )

    def document(self, ontology_id: str) -> Ontology:
        if ontology_id not in self.documents:
            raise ValueError(f"Unknown ontology_id: {ontology_id}")
        return self.documents[ontology_id]

    def list_ontologies(self) -> dict:
        return {
            "ontologies": [
                self.documents[key].source.model_dump() for key in sorted(self.documents)
            ]
        }

    def list_classes(self, ontology_id: str, offset: int = 0, limit: int = 100) -> dict:
        doc = self.document(ontology_id)
        return {
            "source": doc.source.model_dump(),
            **page(list(map(str, doc.named_classes())), offset, limit),
        }

    def get_entity(self, ontology_id: str, iri: str) -> dict:
        doc = self.document(ontology_id)
        node = parse_iri(iri)
        if not any(doc.graph.triples((node, None, None))):
            raise ValueError(f"Named subject not found: {iri}")
        types = {obj for obj in doc.graph.objects(node, RDF.type) if isinstance(obj, URIRef)}
        relations = self.get_relations(ontology_id, iri, limit=20)
        return {
            "source": doc.source.model_dump(),
            "iri": iri,
            "documentation_urls": doc.documentation_urls(iri),
            "types": sorted(map(str, types)),
            "kinds": entity_kinds(types),
            "parents": doc.parents(node),
            "children": doc.children(node),
            "statements": relations["items"],
            "relations_total": relations["total"],
            "relations_truncated": relations["next_offset"] is not None,
        }

    def get_relations(
        self,
        ontology_id: str,
        node: str,
        direction: Direction = "outgoing",
        offset: int = 0,
        limit: int = 100,
    ) -> dict:
        doc = self.document(ontology_id)
        term = parse_node(node)
        if direction not in {"outgoing", "incoming", "both"}:
            raise ValueError("Invalid relation direction")
        directions = ("outgoing", "incoming") if direction == "both" else (direction,)
        triples = list(
            dict.fromkeys(t for d in directions for t in sorted_triples(doc.graph, term, d))
        )
        return {
            "source": doc.source.model_dump(),
            "node": node,
            "documentation_urls": doc.documentation_urls(node),
            "direction": direction,
            **page([describe_statement(t).model_dump() for t in triples], offset, limit),
        }

    def search_entities(
        self,
        ontology_id: str,
        query: str,
        kind: Kind = "all",
        mode: SearchMode = "lexical",
        offset: int = 0,
        limit: int = 20,
        hypothesis: str | None = None,
    ) -> dict:
        doc = self.document(ontology_id)
        index = self.indices[ontology_id]
        hits = index.search(query, kind, mode, hypothesis)
        return {
            "source": doc.source.model_dump(),
            "query": query,
            "mode": mode,
            "hyde_used": hypothesis is not None,
            "embedding_model": index.embedding_model,
            **page(
                [
                    {**hit.model_dump(), "documentation_urls": doc.documentation_urls(hit.iri)}
                    for hit in hits
                ],
                offset,
                limit,
            ),
        }

    def retrieve_context(
        self,
        ontology_id: str,
        query: str,
        kind: Kind = "all",
        mode: SearchMode = "lexical",
        options: ContextOptions | None = None,
        hypothesis: str | None = None,
    ) -> dict:
        doc = self.document(ontology_id)
        options = options or ContextOptions()
        hits = self.indices[ontology_id].search(query, kind, mode, hypothesis)
        seeds = hits[: options.seed_limit]
        return {
            "source": doc.source.model_dump(),
            "query": query,
            "mode": mode,
            "hyde_used": hypothesis is not None,
            "options": options.model_dump(),
            "search_total": len(hits),
            "seeds": [
                {
                    "iri": h.iri,
                    "name": h.name,
                    "score": h.score,
                    "scores": h.scores,
                    "documentation_urls": doc.documentation_urls(h.iri),
                }
                for h in seeds
            ],
            **graph_context(doc, [hit.iri for hit in seeds], options),
        }
