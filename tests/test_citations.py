import pytest

from owl_rag.agent.answer import finish_answer
from owl_rag.agent.citations import normalize_citations
from owl_rag.agent.sources import Sources


@pytest.mark.parametrize("marker", ["【S2‑S6】", "[S2-S6]", "[S2–S6]", "[S2, S3; S4-S6]"])
def test_range_citations_retain_the_actual_paper_sources(marker):
    sources = [
        {
            "id": f"S{i}",
            "type": "pdf" if 2 <= i <= 6 else "ontology",
            "title": f"Source {i}",
            "url": f"https://example.org/source/{i}",
        }
        for i in range(1, 11)
    ]
    answer, selected = finish_answer(f"Ontology [S1]. HyDE {marker}.", sources)
    assert [s["id"] for s in selected] == [f"S{i}" for i in range(1, 7)]
    assert "HyDE [2] [3] [4] [5] [6]." in answer
    assert "【" not in answer and "S2" not in answer
    assert "6. [Source 6]" in answer


def test_large_or_unknown_citation_ranges_cannot_invent_sources():
    assert normalize_citations("Claim [S1-S999999999] [S99].", {"S1", "S3"}) == (
        "Claim [S1] [S3] ."
    )


def test_numbered_source_catalogue_is_removed_without_losing_following_sections():
    sources = [{"id": "S1", "title": "Real paper", "url": "https://example.org/paper"}]
    draft = (
        "HyDE generates a hypothetical document [S1].\n\n"
        "### 5. Sources used\n\n| ID | Invented source catalogue |\n| S999 | Wrong |\n\n"
        "### 6. Design recommendations\nKeep embeddings local.\n\n"
        "Sources:\nThe model wrote another bibliography."
    )
    answer, _ = finish_answer(draft, sources)
    assert "Sources used" not in answer and "S999" not in answer
    assert "Design recommendations" in answer and "Keep embeddings local." in answer
    assert answer.count("Sources:") == 1
    assert "another bibliography" not in answer


def test_ontology_documentation_links_keep_identity_and_normalize_invisible_markers():
    ledger = Sources()
    iri = "https://example.org/architecture#Qdrant"
    ledger.collect(
        "owl__get_entity",
        {
            "source": {"ontology_id": "test"},
            "iri": iri,
            "documentation_urls": ["https://qdrant.tech/documentation/"],
        },
    )
    answer, selected = finish_answer("Use Qdrant [\u200bS1].", ledger.entries)
    assert selected[0]["iri"] == iri
    assert "[Qdrant](<https://qdrant.tech/documentation/>)" in answer
    assert "related documentation" in answer
    assert "example.org" not in answer and "\u200b" not in answer
    assert "Use Qdrant [1]." in answer


def test_placeholder_without_documentation_is_a_readable_name_not_a_fake_link():
    sources = [{"id": "S1", "type": "ontology", "iri": "https://example.org/onto#Role"}]
    answer, _ = finish_answer("A role [S1].", sources)
    assert "1. Role" in answer and "https://example.org" not in answer
    assert normalize_citations("code\u200bword [\u200bS1]", {"S1"}) == "code\u200bword [S1]"
