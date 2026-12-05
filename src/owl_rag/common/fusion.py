"""Reciprocal rank fusion: combine ranks without mixing raw similarity scales."""

from typing import Any

from qdrant_client import models
from qdrant_client.hybrid.fusion import reciprocal_rank_fusion


def fuse_rankings(
    channels: dict[str, list[dict[str, Any]]], *, key: str = "id", k: int = 60
) -> list[dict[str, Any]]:
    """Deduplicate each channel; use one-based ranks and deterministic tie breaks.

    Inputs must already be filtered to the permitted scope and ordered by relevance.
    Channel scores remain available for inspection; the final score is the RRF sum.
    """
    if k < 1:
        raise ValueError("RRF k must be positive")
    merged: dict[str, dict[str, Any]] = {}
    responses = []
    for channel, hits in channels.items():
        seen: set[str] = set()
        points = []
        for hit in hits:
            identifier = str(hit[key])
            if identifier in seen:
                continue
            seen.add(identifier)
            rank = len(seen)
            if identifier not in merged:
                merged[identifier] = {**hit, "score": 0.0, "scores": {}, "ranks": {}}
            result = merged[identifier]
            result["scores"][channel] = float(hit["score"])
            result["ranks"][channel] = rank
            points.append(models.ScoredPoint(id=identifier, version=0, score=float(hit["score"])))
        responses.append(points)
    # Qdrant uses zero-based positions; k+1 preserves our existing one-based k=60 scores.
    for point in reciprocal_rank_fusion(responses, limit=len(merged), ranking_constant_k=k + 1):
        hit = merged[str(point.id)]
        hit["score"] = hit["scores"]["rrf"] = point.score
    return sorted(merged.values(), key=lambda hit: (-hit["score"], str(hit[key])))
