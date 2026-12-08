import pytest
from rdflib import OWL, Graph, URIRef

from owl_rag.common.models import ContextOptions
from owl_rag.ontology.graph import Ontology
from owl_rag.ontology.search import EntityIndex
from owl_rag.ontology.service import OntologyService


def test_entity_inspection_distinguishes_individuals_and_preserves_relations(tmp_path):
    path = tmp_path / "workflow.ttl"
    path.write_text("""
        @prefix owl: <http://www.w3.org/2002/07/owl#> .
        @prefix ex: <https://example.org/> .
        ex:workflow a owl:NamedIndividual, ex:ComponentSpecification;
            ex:hasRole ex:WorkflowOrchestration;
            ex:candidateTechnology ex:Temporal, ex:DBOS .
    """)
    ontology = Ontology.load("test", path, "turtle")
    service = OntologyService([ontology])
    result = service.get_entity("test", "https://example.org/workflow")
    assert result["kinds"] == ["individual"]
    assert set(result["types"]) == {
        str(OWL.NamedIndividual),
        "https://example.org/ComponentSpecification",
    }
    assert str(OWL.Class) not in result["types"]
    assert result["parents"] == result["children"] == []
    statements = result["statements"]
    assert {
        s["object"]["value"] for s in statements if s["predicate"].endswith("candidateTechnology")
    } == {"https://example.org/Temporal", "https://example.org/DBOS"}
    assert result["relations_total"] == 5 and not result["relations_truncated"]
    for index in range(25):
        ontology.graph.add(
            (
                URIRef("https://example.org/workflow"),
                URIRef("https://example.org/link"),
                URIRef(f"https://example.org/node{index}"),
            )
        )
    bounded = service.get_entity("test", "https://example.org/workflow")
    assert len(bounded["statements"]) == 20
    assert bounded["relations_truncated"] and bounded["relations_total"] == 30
    assert (
        len(service.get_relations("test", "https://example.org/workflow", offset=20)["items"]) == 10
    )


def test_bm25_labels_descriptions_names_and_filters(search_ontology, minimal):
    index = EntityIndex(search_ontology.graph)
    assert index.search("графовая база")[0].iri.endswith("/GraphDatabase")
    assert "label" in index.search("Network storage")[0].matched_fields
    assert "description" in index.search("vertices edges")[0].matched_fields
    assert index.search("https://other.example/GraphDatabase")[0].iri == (
        "https://other.example/GraphDatabase"
    )
    assert {hit.iri for hit in index.search("GraphDatabase", "class")[:2]} == {
        "https://example.org/search/GraphDatabase",
        "https://other.example/GraphDatabase",
    }
    assert all("property" in h.kinds for h in index.search("embedding", "property"))
    assert index.search("VectorService", "individual")[0].iri.endswith("VectorService")
    assert index.search("HiddenRestriction") == []
    assert index.search("word-that-does-not-occur") == []
    hit = EntityIndex(minimal.graph).search("оборудование")[0]
    assert hit.evidence[0].object.language == "ru"
    with pytest.raises(ValueError):
        index.search(" ")


def test_ontology_lookup_is_local_and_names_are_checked_in_each_ontology(search_ontology, minimal):
    service = OntologyService([search_ontology, minimal])
    result = service.search_entities("search", "VectorDatabase", kind="class")
    assert result["mode"] == "lexical"
    assert result["items"][0]["iri"] == "https://example.org/search/VectorDatabase"
    assert service.search_entities("demo", "VectorDatabase")["items"] == []
    assert "embedding_model" not in result and "hyde_used" not in result
    assert set(result["items"][0]["scores"]) == {"bm25", "exact"}
    # Removed vector APIs must not silently perform embedding lookups.
    with pytest.raises(TypeError):
        service.search_entities("search", "VectorDatabase", mode="vector")


def test_context_restrictions_depth_and_limits(minimal):
    service = OntologyService([minimal])
    result = service.retrieve_context("demo", "Computer", options=ContextOptions(seed_limit=1))
    assert any(t["statement"]["predicate"] == str(OWL.onProperty) for t in result["statements"])
    assert any(t["node"]["kind"] == "blank" for t in result["nodes"])
    assert not result["truncated"]
    zero = service.retrieve_context("demo", "Computer", options=ContextOptions(max_depth=0))
    assert len(zero["nodes"]) == 1 and zero["statements"] == []
    for options, reason in [
        (ContextOptions(max_nodes=1), "max_nodes"),
        (ContextOptions(max_statements=1), "max_statements"),
    ]:
        bounded = service.retrieve_context("demo", "Computer", options=options)
        assert bounded["truncated"] and reason in bounded["truncation_reasons"]
        assert len(bounded["nodes"]) <= options.max_nodes
        assert len(bounded["statements"]) <= options.max_statements
    assert service.retrieve_context("demo", "absent")["nodes"] == []


def test_cycles_and_shared_vocabulary_are_bounded(minimal):
    graph = Graph().parse(
        data="""@prefix owl: <http://www.w3.org/2002/07/owl#> .
    <urn:A> a owl:Class; <urn:link> <urn:B> .
    <urn:B> a owl:Class; <urn:link> <urn:A> .
    <urn:Unrelated> a owl:Class .""",
        format="turtle",
    )
    doc = Ontology(source=minimal.source.model_copy(update={"ontology_id": "cycle"}), graph=graph)
    service = OntologyService([doc])
    result = service.retrieve_context("cycle", "urn:A", options=ContextOptions(max_depth=4))
    nodes = [n["node"]["value"] for n in result["nodes"]]
    assert "urn:Unrelated" not in nodes
    assert set(nodes) == {"urn:A", "urn:B", str(OWL.Class)}
    assert len(result["statements"]) == 4
    assert graph.value(URIRef("urn:B"), URIRef("urn:link")) == URIRef("urn:A")
