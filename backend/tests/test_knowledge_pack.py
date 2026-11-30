import io

import pytest
from pypdf import PdfWriter

from app.knowledge_pack import KnowledgePackStore, MAX_FILE_BYTES


def test_add_search_and_remove_local_document(tmp_path):
    path = str(tmp_path / "knowledge.json")
    pack = KnowledgePackStore(path)
    doc = pack.add_document("lesson.md", b"CNNs learn image patterns with convolution filters and pooling layers.")

    assert doc["name"] == "lesson.md"
    assert doc["type"] == "md"
    assert len(pack.list_documents()) == 1
    hits = pack.search("How do convolution filters find image patterns?")
    assert hits
    assert hits[0]["source"] == "lesson.md"
    assert "convolution" in hits[0]["excerpt"]

    # Only a matching passage is returned; unrelated questions do not get a random excerpt.
    assert pack.search("ancient ocean volcano") == []
    loaded = KnowledgePackStore(path)
    assert loaded.list_documents()[0]["id"] == doc["id"]
    assert loaded.remove_document(doc["id"])
    assert loaded.list_documents() == []
    assert KnowledgePackStore(path).list_documents() == []


def test_file_name_is_reduced_to_a_safe_display_name(tmp_path):
    pack = KnowledgePackStore(str(tmp_path / "knowledge.json"))
    doc = pack.add_document("../../private/notes.txt", b"A short note about local model training.")
    assert doc["name"] == "notes.txt"


def test_reject_unsupported_empty_and_oversized_files(tmp_path):
    pack = KnowledgePackStore(str(tmp_path / "knowledge.json"))
    with pytest.raises(ValueError, match="file type is not supported"):
        pack.add_document("script.py", b"print('no')")
    with pytest.raises(ValueError, match="file is empty"):
        pack.add_document("empty.txt", b"")
    with pytest.raises(ValueError, match="8 MB or smaller"):
        pack.add_document("large.txt", b"a" * (MAX_FILE_BYTES + 1))
    with pytest.raises(ValueError, match="UTF-8"):
        pack.add_document("bad.txt", b"\xff\xfe\xfa")
    assert pack.list_documents() == []


def test_scanned_pdf_reports_that_ocr_is_not_supported(tmp_path):
    pdf = PdfWriter()
    pdf.add_blank_page(width=300, height=300)
    content = io.BytesIO()
    pdf.write(content)
    pack = KnowledgePackStore(str(tmp_path / "knowledge.json"))
    with pytest.raises(ValueError, match="OCR"):
        pack.add_document("scan.pdf", content.getvalue())


def test_remove_unknown_document_returns_false(tmp_path):
    pack = KnowledgePackStore(str(tmp_path / "knowledge.json"))
    assert not pack.remove_document("not-a-document")
