import io
import json
import os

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


def test_tokens_keep_devanagari_words_whole():
    """Fixed 2026-12-08: combining marks stay inside the word (advisory bug 1)."""
    from app.knowledge_pack import _tokens
    assert _tokens("धर्मो रक्षति रक्षितः") == ["धर्मो", "रक्षति", "रक्षितः"]
    assert _tokens("संस्कृतम् अध्येतुम् इच्छामि") == ["संस्कृतम्", "अध्येतुम्", "इच्छामि"]
    # English, Spanish and digits behave exactly as before the fix.
    assert _tokens("the cat sat on the mat") == ["the", "cat", "sat", "on", "the", "mat"]
    assert _tokens("El gato se sentó en la alfombra")[0] == "el"  # casefolded
    assert _tokens("room 12 ok") == ["room", "12", "ok"]


def test_stopwords_include_spanish_and_hindi_function_words():
    """Fixed 2026-12-08: ranking is no longer silently English-only (advisory bug 3)."""
    from app.knowledge_pack import _STOP_WORDS, _tokens
    spanish = _tokens("El gato se sentó en la alfombra")
    assert sum(1 for t in spanish if t in _STOP_WORDS) >= 3  # el, se, en, la
    english = _tokens("the cat sat on the mat")
    assert sum(1 for t in english if t in _STOP_WORDS) >= 2  # the, on, the
    assert {"el", "de", "que", "por"} <= _STOP_WORDS
    assert {"की", "को", "में", "और", "है"} <= _STOP_WORDS



# --- encryption at rest (Wave 0 item 4, 2026-12-08) ---

def test_pack_is_encrypted_on_disk_and_round_trips(tmp_path):
    path = str(tmp_path / "knowledge.json")
    pack = KnowledgePackStore(path)
    pack.add_document("lesson.md", b"Convolution filters and pooling layers.")

    raw = open(path, "rb").read()
    assert b"Convolution filters" not in raw, "document text must not be readable on disk"
    assert json.loads(raw.decode())["format"] == "cnnbuddy.encrypted-local-state.v1"
    assert os.path.isfile(path + ".key")
    if os.name != "nt":  # Windows uses DPAPI; POSIX mode bits do not describe its ACL.
        assert os.stat(path + ".key").st_mode & 0o777 == 0o600

    hits = KnowledgePackStore(path).search("convolution filters")
    assert hits and hits[0]["source"] == "lesson.md"


def test_plaintext_pack_migrates_to_encrypted_on_open(tmp_path):
    path = str(tmp_path / "knowledge.json")
    doc = {"id": "d1", "name": "old.md", "type": "md", "size_bytes": 40,
           "character_count": 40, "uploaded_at": "2026-01-01T00:00:00+00:00",
           "pages": [{"page": 1, "text": "legacy plaintext lesson about pooling."}],
           "chunks": [{"page": 1, "text": "legacy plaintext lesson about pooling."}]}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"documents": {"d1": doc}}, handle, ensure_ascii=False)

    pack = KnowledgePackStore(path)  # opening a pre-2026-12-08 pack migrates it
    assert pack.list_documents()[0]["name"] == "old.md"
    raw = open(path, "rb").read()
    assert b"legacy plaintext" not in raw, "migration must rewrite the file encrypted"
    assert json.loads(raw.decode())["format"] == "cnnbuddy.encrypted-local-state.v1"
    assert pack.search("pooling")


def test_wrong_key_is_refused_without_touching_the_file(tmp_path):
    path = str(tmp_path / "knowledge.json")
    pack = KnowledgePackStore(path)
    pack.add_document("lesson.md", b"Secret lesson text about pooling.")
    before = open(path, "rb").read()
    with open(path + ".key", "wb") as handle:
        handle.write(b"\x42" * 32)  # different, valid-length key
    with pytest.raises(ValueError, match="could not decrypt"):
        KnowledgePackStore(path)
    assert open(path, "rb").read() == before, "a wrong key must never rewrite the pack"


def test_tampered_ciphertext_is_refused(tmp_path):
    path = str(tmp_path / "knowledge.json")
    pack = KnowledgePackStore(path)
    pack.add_document("lesson.md", b"Secret lesson text about pooling.")
    envelope = json.loads(open(path, "r", encoding="utf-8").read())
    data = envelope["data"]
    envelope["data"] = ("0" if data[0] != "0" else "1") + data[1:]  # flip one hex digit
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(envelope, handle)
    with pytest.raises(ValueError, match="could not decrypt"):
        KnowledgePackStore(path)


def test_missing_key_is_refused_instead_of_overwriting(tmp_path):
    path = str(tmp_path / "knowledge.json")
    pack = KnowledgePackStore(path)
    pack.add_document("lesson.md", b"Secret lesson text about pooling.")
    before = open(path, "rb").read()
    os.unlink(path + ".key")
    with pytest.raises(ValueError, match="key is missing"):
        KnowledgePackStore(path)
    assert open(path, "rb").read() == before, "without the key the pack must be left alone"
