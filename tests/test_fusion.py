import pytest

from owl_rag.common.fusion import fuse_rankings


def test_sdk_fusion_keeps_existing_scores_deduplication_and_channel_diagnostics():
    hits = fuse_rankings(
        {
            "query": [
                {"id": "a", "score": 0.9},
                {"id": "a", "score": 0.8},
                {"id": "b", "score": 0.7},
            ],
            "hyde": [{"id": "b", "score": 0.95}],
        }
    )
    assert [hit["id"] for hit in hits] == ["b", "a"]
    assert hits[0]["score"] == pytest.approx(1 / 62 + 1 / 61)
    assert hits[0]["ranks"] == {"query": 2, "hyde": 1}
    assert hits[1]["score"] == pytest.approx(1 / 61)
    assert hits[1]["scores"]["query"] == 0.9
