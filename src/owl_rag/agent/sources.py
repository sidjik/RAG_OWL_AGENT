"""Bound and collect evidence returned by agent tools."""

import json
from copy import deepcopy
from typing import Any


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def bounded_data(value: dict, limit: int) -> tuple[dict, bool]:
    """Drop complete list entries rather than cut JSON or alter evidence strings."""
    value = deepcopy(value)
    truncated = False

    def find_lists(obj, found):
        if isinstance(obj, dict):
            for child in obj.values():
                find_lists(child, found)
        elif isinstance(obj, list) and obj:
            found.append(obj)
            for child in obj:
                find_lists(child, found)

    while len(json_text(value)) > limit:
        lists: list[list] = []
        find_lists(value, lists)
        if not lists:
            return {
                "error": "Tool output exceeds the context budget; request a smaller result"
            }, True
        max(lists, key=lambda items: len(json_text(items))).pop()
        truncated = True
    return value, truncated


class Sources:
    def __init__(self):
        self.entries: list[dict] = []
        self.keys: dict[str, str] = {}

    def _add(self, key: str, entry: dict) -> dict:
        if key not in self.keys:
            source_id = f"S{len(self.entries) + 1}"
            self.keys[key] = source_id
            self.entries.append({**entry, "id": source_id})
        return next(e for e in self.entries if e["id"] == self.keys[key])

    def collect(self, tool: str, data: dict) -> list[dict]:
        found = []
        source = data.get("source")
        if (
            isinstance(source, dict)
            and source.get("ontology_id")
            and tool not in {"owl__list_ontologies", "owl__list_classes"}
        ):
            resource = data.get("iri") or data.get("node")
            if not resource:
                candidates = data.get("seeds") or data.get("items") or []
                resource = next(
                    (
                        item.get("iri")
                        for item in candidates
                        if isinstance(item, dict) and item.get("iri")
                    ),
                    None,
                )
            has_evidence = bool(data.get("items") or data.get("statements") or data.get("iri"))
            if has_evidence:
                documentation = data.get("documentation_urls", [])
                if not documentation:
                    documentation = next(
                        (
                            item.get("documentation_urls", [])
                            for item in (data.get("seeds") or data.get("items") or [])
                            if isinstance(item, dict) and item.get("iri") == resource
                        ),
                        [],
                    )
                key = json_text([tool, data])
                found.append(
                    self._add(
                        key,
                        {
                            "type": "ontology",
                            "title": resource or source["ontology_id"],
                            "iri": resource,
                            "url": documentation[0] if documentation else None,
                            "reference_type": "related_documentation"
                            if documentation
                            else "ontology",
                            "source": source,
                            "tool": tool,
                            "evidence": data,
                        },
                    )
                )
        # HyDE hypotheses and web search snippets are intentionally not source entries.
        for hit in data.get("hits", []):
            if (
                not isinstance(hit, dict)
                or not hit.get("text")
                or hit.get("source_type") not in {"web", "pdf"}
            ):
                continue
            key = json_text([hit.get("document_id"), hit.get("version"), hit.get("chunk_index")])
            entry = self._add(key, {"type": hit["source_type"], **hit})
            # Keep the vector point ID, but bind the passage to its citation ID.
            hit["citation_id"] = entry["id"]
            found.append(entry)
        return [
            {k: v for k, v in item.items() if k in {"id", "type", "title", "url", "iri", "page"}}
            for item in found
        ]
