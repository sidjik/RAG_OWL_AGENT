from io import BytesIO

import httpx
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from owl_rag.knowledge.ingest import download
from owl_rag.knowledge.papers import index_pdf
from owl_rag.knowledge.service import CHUNKER_VERSION, KnowledgeService


def pdf_bytes(text="Vector embeddings represent semantic meaning"):
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = stream
    writer.add_blank_page(width=300, height=300)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_pdf_pages_provenance_and_idempotent_ingestion(store):
    service = KnowledgeService(store)
    content = pdf_bytes()
    first = index_pdf(service, content, "Test paper", "https://example.org/paper.pdf")
    assert first["status"] == "indexed" and first["empty_pages"] == [2]
    hits = service.search("meaning", source_type="pdf")["hits"]
    assert hits[0]["page"] == 1 and hits[0]["version"] == first["version"]
    assert hits[0]["url"] == "https://example.org/paper.pdf"
    assert service.search("meaning", workspace="other")["hits"] == []
    old_encode = store.encoder.encode

    def forbidden(_):
        raise AssertionError("Unchanged PDF must not call the embedding API")

    store.encoder.encode = forbidden
    assert (
        index_pdf(service, content, "Test paper", "https://example.org/paper.pdf")["status"]
        == "unchanged"
    )
    store.encoder.encode = old_encode
    changed = index_pdf(
        service,
        pdf_bytes("Graph vertices and edges"),
        "Test paper",
        "https://example.org/paper.pdf",
    )
    assert changed["version"] != first["version"]
    assert store.client.count(store.collection, exact=True).count == 1


def test_download_rejects_html_and_reuses_local_pdf(tmp_path):
    target = tmp_path / "paper.pdf"
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text="<html>error</html>"))
    ) as client:
        with pytest.raises(ValueError, match="PDF"):
            download("https://example.org/doc", target, client)
        assert not target.exists()
        content = pdf_bytes()
        target.write_bytes(content)
        assert download("https://example.org/doc", target, client) == content


def test_pdf_reindexes_after_chunker_change_even_at_equal_chunk_count(store):
    service = KnowledgeService(store)
    content = pdf_bytes()
    first = index_pdf(service, content, "Paper", "https://example.org/paper.pdf")
    hits = service.search("embedding", source_type="pdf")["hits"]
    store.client.set_payload(
        store.collection, {"chunker": "old-splitter"}, points=[hit["id"] for hit in hits]
    )
    second = index_pdf(service, content, "Paper", "https://example.org/paper.pdf")
    assert second["status"] == "indexed"
    assert second["version"] == first["version"]
    assert store.client.count(store.collection, exact=True).count == first["indexed_chunks"]
    assert service.search("embedding", source_type="pdf")["hits"][0]["chunker"] == CHUNKER_VERSION
