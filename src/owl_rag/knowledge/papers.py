"""PDF extraction with page provenance; no LLM or OCR is involved."""

import hashlib
from io import BytesIO

from pypdf import PdfReader

from owl_rag.common.vector_store import VectorRecord
from owl_rag.knowledge.service import CHUNKER_VERSION, KnowledgeService, chunks, validate_workspace
from owl_rag.knowledge.web import canonical_url


def index_pdf(
    service: KnowledgeService, content: bytes, title: str, url: str, workspace="default"
) -> dict:
    validate_workspace(workspace)
    url = canonical_url(url)
    if not content.startswith(b"%PDF-") or len(content) > 25_000_000:
        raise ValueError("Expected a PDF smaller than 25 MB")
    reader = PdfReader(BytesIO(content))
    if reader.is_encrypted or len(reader.pages) > 200:
        raise ValueError("Encrypted PDFs and PDFs exceeding 200 pages are unsupported")
    document_id = hashlib.sha256(("pdf:" + url).encode()).hexdigest()
    version = "sha256:" + hashlib.sha256(content).hexdigest()
    records: list[VectorRecord] = []
    empty_pages = []
    for page_number, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if not text:
            empty_pages.append(page_number)
        for passage in chunks(text):
            index = len(records)
            records.append(
                VectorRecord(
                    key=f"{workspace}:{document_id}:{index}",
                    text=passage,
                    metadata={
                        "workspace": workspace,
                        "source_type": "pdf",
                        "document_id": document_id,
                        "version": version,
                        "url": url,
                        "title": title,
                        "page": page_number,
                        "chunk_index": index,
                        "trust": "external_unverified",
                        "chunker": CHUNKER_VERSION,
                    },
                )
            )
    if not records:
        raise ValueError("PDF contains no extractable text; OCR is not implemented")
    result = {
        "document_id": document_id,
        "version": version,
        "url": url,
        "title": title,
        "pages": len(reader.pages),
        "empty_pages": empty_pages,
        "indexed_chunks": len(records),
    }
    with service._writes:
        if service.store.document_complete(
            workspace, document_id, version, len(records), chunker=CHUNKER_VERSION
        ):
            return {**result, "status": "unchanged"}
        service.store.upsert(records)
        service.store.delete_document_tail(workspace, document_id, len(records))
    return {**result, "status": "indexed"}
