"""Lexical entity lookup by IRI, name, labels and descriptions. No embedding calls."""

import re
from dataclasses import dataclass

from rank_bm25 import BM25Plus
from rdflib import OWL, RDF, RDFS, SKOS, Graph, Literal, URIRef

from owl_rag.common.models import Kind, SearchHit, describe_statement
from owl_rag.ontology.graph import local_name

LABELS = {RDFS.label, SKOS.prefLabel, SKOS.altLabel}
DESCRIPTIONS = {
    RDFS.comment,
    SKOS.definition,
    URIRef("http://purl.org/dc/terms/description"),
    URIRef("http://purl.org/dc/elements/1.1/description"),
}
PROPERTY_TYPES = {
    RDF.Property,
    OWL.ObjectProperty,
    OWL.DatatypeProperty,
    OWL.AnnotationProperty,
    OWL.FunctionalProperty,
    OWL.InverseFunctionalProperty,
    OWL.TransitiveProperty,
    OWL.SymmetricProperty,
    OWL.AsymmetricProperty,
    OWL.ReflexiveProperty,
    OWL.IrreflexiveProperty,
}


def tokens(text: str) -> list[str]:
    """Unicode words plus CamelCase parts, retaining the original identifier."""
    words = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    result = []
    for word in words:
        result.append(word.casefold())
        split = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", word)
        split = re.sub(r"([a-z\d])([A-Z])", r"\1 \2", split)
        if split != word:
            result.extend(part.casefold() for part in split.split())
    return result


@dataclass(frozen=True)
class Entity:
    iri: URIRef
    name: str
    types: list[str]
    kinds: list[str]
    triples: list[tuple]
    fields: list[tuple[str, str, tuple | None]]


def entity_kinds(types: set[URIRef]) -> list[str]:
    kinds = []
    if OWL.Class in types or RDFS.Class in types:
        kinds.append("class")
    if types & PROPERTY_TYPES:
        kinds.append("property")
    if OWL.NamedIndividual in types:
        kinds.append("individual")
    if OWL.Ontology in types:
        kinds.append("ontology")
    return kinds or ["other"]


class EntityIndex:
    def __init__(self, graph: Graph):
        outgoing: dict[URIRef, list[tuple]] = {}
        for triple in graph:
            if isinstance(triple[0], URIRef):
                outgoing.setdefault(triple[0], []).append(triple)
        self.entities = []
        for iri in sorted(outgoing, key=str):
            triples = sorted(outgoing[iri], key=lambda t: tuple(term.n3() for term in t))
            types = {o for _, p, o in triples if p == RDF.type and isinstance(o, URIRef)}
            fields: list[tuple[str, str, tuple | None]] = [("name", local_name(iri), None)]
            for triple in triples:
                _, predicate, obj = triple
                if isinstance(obj, Literal) and predicate in LABELS | DESCRIPTIONS:
                    field = "label" if predicate in LABELS else "description"
                    fields.append((field, str(obj), triple))
            self.entities.append(
                Entity(
                    iri,
                    local_name(iri),
                    sorted(map(str, types)),
                    entity_kinds(types),
                    triples,
                    fields,
                )
            )
        self.texts = ["\n".join(value for _, value, _ in e.fields) for e in self.entities]
        corpus = [tokens(text) for text in self.texts]
        # delta=0: no baseline score for documents that do not contain query words.
        # BM25Plus IDF is positive even in tiny ontologies with common words.
        self.bm25 = BM25Plus(corpus, k1=1.2, b=0.75, delta=0) if any(corpus) else None

    def search(
        self,
        query: str,
        kind: Kind = "all",
    ) -> list[SearchHit]:
        query = query.strip()
        if not query or len(query.encode("utf-8")) > 4096:
            raise ValueError("query must contain 1..4096 UTF-8 bytes after trimming")
        if kind not in {"all", "class", "property", "individual", "ontology", "other"}:
            raise ValueError("Invalid entity kind")
        query_tokens = list(dict.fromkeys(tokens(query)))
        word_set = set(query_tokens)
        lexical = self.bm25.get_scores(query_tokens) if self.bm25 else [0.0] * len(self.entities)
        candidates = [i for i, e in enumerate(self.entities) if kind == "all" or kind in e.kinds]
        exact = {}
        for i in candidates:
            e = self.entities[i]
            exact[i] = (
                8.0
                if str(e.iri) == query
                else (
                    4.0
                    if any(
                        query.casefold() == value.casefold()
                        for field, value, _ in e.fields
                        if field in {"label", "name"}
                    )
                    else 0.0
                )
            )
        scores = {i: float(lexical[i]) + exact[i] for i in candidates}
        hits = []
        for i in sorted(candidates, key=lambda i: (-scores[i], str(self.entities[i].iri))):
            if scores[i] <= 0:
                continue
            entity = self.entities[i]
            matched_fields = set()
            evidence = set()
            if exact[i] == 8:
                matched_fields.add("iri")
            for field, value, triple in entity.fields:
                if word_set.intersection(tokens(value)) or query.casefold() == value.casefold():
                    matched_fields.add(field)
                    if triple:
                        evidence.add(triple)
            if not evidence:
                evidence.update(t for t in entity.triples if t[1] == RDF.type)
                if not evidence:
                    evidence.update(entity.triples[:1])
            parts = {"bm25": float(lexical[i]), "exact": exact[i]}
            hits.append(
                SearchHit(
                    iri=str(entity.iri),
                    name=entity.name,
                    types=entity.types,
                    kinds=entity.kinds,
                    score=scores[i],
                    scores=parts,
                    matched_fields=sorted(matched_fields),
                    evidence=[
                        describe_statement(t)
                        for t in sorted(evidence, key=lambda t: tuple(term.n3() for term in t))
                    ],
                )
            )
        return hits
