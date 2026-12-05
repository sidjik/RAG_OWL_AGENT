"""Download the curated paper manifest and populate external knowledge in Qdrant."""

import argparse
import hashlib
import json
from pathlib import Path

import httpx

from owl_rag.common.config import configured_store
from owl_rag.knowledge.papers import index_pdf
from owl_rag.knowledge.service import KnowledgeService


def download(url: str, target: Path, client: httpx.Client) -> bytes:
    # Only the repository-owned manifest drives downloads; this is not a public URL-fetch tool.
    if target.exists():
        return target.read_bytes()
    target.parent.mkdir(parents=True, exist_ok=True)
    content = bytearray()
    with client.stream("GET", url) as response:
        response.raise_for_status()
        for block in response.iter_bytes():
            content.extend(block)
            if len(content) > 25_000_000:
                raise ValueError("Paper exceeds the 25 MB download limit")
    if not content.startswith(b"%PDF-"):
        raise ValueError("Paper URL did not return a PDF")
    target.write_bytes(content)
    return bytes(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="library/papers.json")
    parser.add_argument("--cache", default="data/papers")
    parser.add_argument("--workspace", default="default")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    entries = json.loads(Path(args.manifest).read_text())
    store = None if args.download_only else configured_store("knowledge_chunks", required=True)
    try:
        service = KnowledgeService(store) if store else None
        with httpx.Client(timeout=90, follow_redirects=True) as client:
            for entry in entries:
                target = (
                    Path(args.manifest).parent / entry["file"]
                    if entry.get("file")
                    else Path(args.cache)
                    / (hashlib.sha256(entry["url"].encode()).hexdigest() + ".pdf")
                )
                content = download(entry["url"], target, client)
                result = (
                    index_pdf(service, content, entry["title"], entry["url"], args.workspace)
                    if service
                    else {"file": str(target), "sha256": hashlib.sha256(content).hexdigest()}
                )
                print(json.dumps(result), flush=True)
    finally:
        if store:
            store.client.close()


if __name__ == "__main__":
    main()
