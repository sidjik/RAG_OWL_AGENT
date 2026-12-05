import json
import secrets

import numpy as np
import pytest

from owl_rag.common.vector_store import VectorRecord
from owl_rag.knowledge.service import KnowledgeService, chunks
from owl_rag.knowledge.web import TavilySearch, WebPage, canonical_url

TEXT = "Vector databases index embedding vectors for semantic retrieval. " * 40


class Web:
    def search(self, query, max_results):
        return [
            WebPage("https://example.org/article#section", "Vectors", "snippet", TEXT),
            WebPage("https://example.org/article", "Duplicate", "snippet", TEXT),
            WebPage("https://example.org/empty", "No extraction", "snippet", None),
            WebPage("http://127.0.0.1/private", "Local", "snippet", TEXT),
        ][:max_results]


class Generator:
    def generate(self, system, prompt):
        assert "hypothetical" in system
        return json.dumps(
            {
                "query": "meaning representation",
                "hypothesis": "Vector databases store embeddings for semantic similarity search.",
            }
        )


def test_prepared_hyde_keeps_curated_pdf_scope_without_another_llm_call(store):
    class UnexpectedGenerator:
        def generate(self, system, prompt):
            raise AssertionError("A prepared hypothesis must be reused")

    store.upsert(
        [
            VectorRecord(
                "paper",
                "Dense embedding retrieval paper",
                {
                    "workspace": "default",
                    "source_type": "pdf",
                    "document_id": "paper",
                    "version": "v1",
                    "chunk_index": 0,
                },
            ),
            VectorRecord(
                "web",
                "Vector embedding semantic meaning",
                {
                    "workspace": "default",
                    "source_type": "web",
                    "document_id": "web",
                    "version": "v1",
                    "chunk_index": 0,
                },
            ),
        ]
    )
    result = KnowledgeService(store, UnexpectedGenerator()).search(
        "embedding", source_type="pdf", hypothesis="Vector retrieval finds semantic passages."
    )
    assert result["method"] == "query_hyde_rrf"
    assert result["hits"] and {h["document_id"] for h in result["hits"]} == {"paper"}


def test_research_local_first_web_ingestion_and_later_reuse(store):
    class Assessment:
        def generate(self, system, prompt):
            if "Judge whether" in system:
                return '{"sufficient":true}'
            return (
                '{"query":"embedding","hypothesis":"Vector embeddings describe semantic meaning."}'
            )

    class Search(Web):
        calls = 0

        def search(self, query, max_results):
            self.calls += 1
            return super().search(query, max_results)

    web = Search()
    service = KnowledgeService(store, Assessment(), web)
    first = service.research("embedding")
    assert first["web_attempted"] is True and first["hits"]
    assert first["ingestion"]["indexed_documents"] == 1
    count = store.client.count(store.collection, exact=True).count
    second = service.research("embedding")
    assert second["web_status"] == "not_needed" and second["hits"]
    assert web.calls == 1
    assert store.client.count(store.collection, exact=True).count == count
    assert KnowledgeService(store).research("other", allow_web=False)["web_status"] == "disabled"
    assert KnowledgeService(store).research("other")["web_status"] == "unavailable"


def test_refreshed_search_failure_keeps_local_evidence_after_web_write(store, monkeypatch):
    class Assessment:
        def generate(self, system, prompt):
            return '{"sufficient":false}'

    service = KnowledgeService(store, Assessment(), Web())
    service.index_web_page(
        "https://example.org/old", "Existing source", TEXT, "embedding", "default"
    )
    original = service._search
    searches = []

    def flaky(*args, **kwargs):
        if searches:
            raise RuntimeError("sensitive provider detail")
        result = original(*args, **kwargs)
        searches.append(result)
        return result

    monkeypatch.setattr(service, "_search", flaky)
    result = service.research("embedding", hypothesis="Embedding vectors describe semantics.")
    assert result["hits"] == searches[0]["hits"]
    assert result["ingestion"]["indexed_documents"] == 1
    assert result["web_status"] == "indexed"
    assert "refreshed retrieval failed" in result["warning"]
    assert "sensitive provider detail" not in json.dumps(result)


def test_failed_web_enrichment_keeps_existing_passages(store):
    class Assessment:
        def generate(self, system, prompt):
            return '{"sufficient":false}'

    class BrokenWeb:
        def search(self, query, max_results):
            raise RuntimeError("Provider unavailable")

    service = KnowledgeService(store, Assessment(), BrokenWeb())
    service.index_web_page("https://example.org/local", "Existing", TEXT, "embedding", "default")
    result = service.research("embedding", hypothesis="Vector embeddings")
    assert result["web_status"] == "failed" and result["web_attempted"] is True
    assert result["hits"] and result["hits"][0]["url"] == "https://example.org/local"


def test_web_ingestion_metadata_dedup_and_hyde_never_writes(store):
    service = KnowledgeService(store, Generator(), Web())
    result = service.web_search_and_index("how embeddings work")
    assert result["indexed_documents"] == 1
    assert len(result["results"]) == 3  # Canonical duplicate is ignored.
    assert result["results"][1]["status"] == "skipped"
    count = store.client.count(store.collection, exact=True).count
    assert count > 1
    service.web_search_and_index("how embeddings work")
    assert store.client.count(store.collection, exact=True).count == count
    hyde = service.hyde_search("meaning representation")
    assert hyde["hypothesis_is_evidence"] is False
    assert hyde["method"] == "query_hyde_rrf"
    assert hyde["search_query"] == "meaning representation"
    assert hyde["hits"]
    hit = hyde["hits"][0]
    assert hit["url"] == "https://example.org/article"
    assert hit["source_type"] == "web"
    assert hit["trust"] == "external_unverified"
    assert hit["version"].startswith("sha256:") and hit["retrieved_at"]
    assert hit["text"] != hyde["hypothesis"]
    assert {"query", "hyde", "rrf"} == set(hit["scores"])
    assert store.client.count(store.collection, exact=True).count == count
    assert service.search("embedding", workspace="another")["hits"] == []
    assert service.search("embedding", source_type="pdf")["hits"] == []
    assert service.search("embedding")["hyde_used"] is True
    assert service.search("embedding", use_hyde=False)["hyde_used"] is False


def test_updated_url_removes_old_tail_and_preserves_other_workspaces(store):
    service = KnowledgeService(store)
    url = "https://example.org/doc"
    old = service.index_web_page(url, "Old", TEXT, "q", "default")
    service.index_web_page(url, "Separate", TEXT, "q", "other")
    new_text = "Graph vertices and edges support relationship traversal. " * 3
    new = service.index_web_page(url, "New", new_text, "q", "default")
    assert old["version"] != new["version"]
    current = store.search("graph", {"workspace": "default"}, limit=100)
    assert len(current) == 1
    assert current[0]["text"] == new_text.strip()
    assert current[0]["version"] == new["version"]
    assert len(store.search("vector", {"workspace": "other"}, limit=100)) > 1


def test_missing_config_empty_collection_and_validation(store):
    service = KnowledgeService(store)
    assert service.search("something")["hits"] == []
    with pytest.raises(ValueError, match="HYDE_MODEL"):
        service.hyde_search("q")
    with pytest.raises(ValueError, match="TAVILY"):
        service.web_search_and_index("q")
    with pytest.raises(ValueError):
        service.search("q", workspace="../another")
    with pytest.raises(ValueError):
        service.index_web_page("https://example.org", "", "short", "q", "default")
    with pytest.raises(ValueError):
        store.search("q", {})
    with pytest.raises(ValueError):
        store.search("q", {"workspace": "default"}, limit=101)
    with pytest.raises(ValueError):
        chunks("q", overlap=1200)


def test_invalid_hyde_request_does_not_call_model(store):
    class Generator:
        def generate(self, system, prompt):
            raise AssertionError("Invalid parameters must be rejected before a paid model call")

    service = KnowledgeService(store, Generator())
    with pytest.raises(ValueError, match="limit"):
        service.hyde_search("question", limit=0)
    with pytest.raises(ValueError, match="source_type"):
        service.hyde_search("question", source_type="invalid")
    with pytest.raises(ValueError, match="workspace"):
        service.prepare_retrieval("question", workspace="../invalid")


@pytest.mark.parametrize(
    "response",
    ["not JSON", "[]", '{"query":1,"hypothesis":"x"}', '{"query":"question","hypothesis":" "}'],
)
def test_invalid_retrieval_preparation_is_rejected(store, response):
    class Generator:
        def generate(self, system, prompt):
            return response

    with pytest.raises(ValueError):
        KnowledgeService(store, Generator()).hyde_search("question")


def test_dense_rrf_recovers_shared_candidate_before_final_limit(store):
    class Encoder:
        model_id = "test-encoder-v1"

        def encode(self, texts):
            vectors = {
                "query": [1.0, 0.0, 0.0],
                "hyde": [0.0, 1.0, 0.0],
                "direct-only": [1.0, 0.0, 0.0],
                "hyde-only": [0.0, 1.0, 0.0],
                "shared": [1.0, 1.0, 0.0],
            }
            return np.asarray([vectors[t] for t in texts])

    store.encoder = Encoder()
    store.upsert(
        [
            VectorRecord(
                f"{workspace}:{text}", text, {"workspace": workspace, "source_type": "web"}
            )
            for workspace in ("default", "other")
            for text in ("direct-only", "hyde-only", "shared")
        ]
    )
    scope = {"workspace": "default", "source_type": "web"}
    assert store.search("query", scope, limit=1)[0]["text"] == "direct-only"
    result = store.search_fused("query", scope, limit=1, hypothesis="hyde")
    assert result[0]["text"] == "shared"
    assert result[0]["ranks"] == {"query": 2, "hyde": 2}
    assert result[0]["score"] == pytest.approx(2 / 62)
    all_hits = store.search_fused("query", scope, limit=10, hypothesis="hyde")
    assert len(all_hits) == 3
    assert all(h["workspace"] == "default" for h in all_hits)
    assert len({h["id"] for h in all_hits}) == 3
    assert store.client.count(store.collection, exact=True).count == 6


def test_model_space_and_invalid_embedding_are_rejected(store):
    store.upsert([VectorRecord("first", "vector", {"workspace": "default"})])
    store.encoder.encode = lambda _: np.zeros((1, 4))
    with pytest.raises(ValueError, match="zero vector"):
        store.search("q", {"workspace": "default"})


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/private",
        "http://localhost/x",
        "http://192.168.1.1/",
        "https://a:b@example.org/",
        "http://host/",
    ],
)
def test_nonpublic_urls(url):
    with pytest.raises(ValueError):
        canonical_url(url)


def test_tavily_sdk_contract(monkeypatch):
    test_key = secrets.token_urlsafe(24)

    class SDK:
        def __init__(self, api_key):
            assert api_key == test_key

        def search(self, **kwargs):
            assert kwargs == {
                "query": "q",
                "max_results": 1,
                "search_depth": "advanced",
                "include_answer": False,
                "include_raw_content": "text",
                "timeout": 60,
            }
            return {
                "results": [
                    {
                        "url": "https://example.org/",
                        "title": "T",
                        "content": "snippet",
                        "raw_content": TEXT,
                    }
                ]
            }

    monkeypatch.setattr("owl_rag.knowledge.web.TavilyClient", SDK)
    result = TavilySearch(test_key).search("q", 1)
    assert result[0].text == TEXT and result[0].snippet == "snippet"
