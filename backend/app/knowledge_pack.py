"""Small, local-only document shelf and keyword search for My Agent.

This is retrieval-augmented chat, not model training: extracted text is kept in an
authenticated-encrypted local JSON file and matching passages are sent to the
configured chat provider only when the user asks a question.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from io import BytesIO
from typing import Any

from pypdf import PdfReader

from .local_storage_crypto import (
    is_envelope,
    load_json as load_encrypted_json,
    load_or_create_key,
    save_json as save_encrypted_json,
)
from .paths import data_path

DATA_PATH = data_path("knowledge_pack.json")
MAX_DOCUMENTS = 20
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_DOCUMENT_CHARS = 500_000
MAX_TOTAL_CHARS = 2_000_000
MAX_PDF_PAGES = 100
CHUNK_CHARS = 900
CHUNK_OVERLAP = 120
SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".pdf"}
_WORDS = re.compile(r"[\w\u0300-\u036F\u0900-\u097F]+", re.UNICODE)
_STOP_WORDS = {
    # Sources: English list predates 2026-12-08; Spanish and Hindi/Sanskrit lists
    # were hand-picked for this repo from ordinary function words (articles,
    # pronouns, postpositions, auxiliaries) — authored here, not copied from a
    # third-party list, so the MIT licence stays clean.
    # English (41)
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "how", "i", "in", "is", "it", "me",
    "my", "of", "on", "or", "our", "the", "this", "to", "was", "we", "what",
    "when", "where", "which", "who", "why", "with", "you", "your",
    # Spanish (33)
    "el", "la", "los", "las", "un", "una", "de", "del", "y", "o", "u",
    "pero", "porque", "que", "se", "en", "con", "por", "para", "sin", "su",
    "sus", "este", "esta", "esto", "ese", "esa", "eso", "es", "son", "era",
    "está", "qué",
    # Hindi / Sanskrit function words (30)
    "है", "हैं", "था", "थी", "थे", "कि", "की", "के", "का", "को", "से", "पर",
    "में", "और", "यह", "ये", "वह", "वे", "एक", "कोई", "नहीं", "तो", "भी",
    "क्या", "कैसे", "जब", "तब", "यदि", "लिए", "द्वारा",
}


def _tokens(text: str) -> list[str]:
    return [word.casefold() for word in _WORDS.findall(text)]


def _safe_name(filename: str) -> str:
    name = str(filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    name = "".join(char for char in name if char.isprintable() and char not in "\r\n\t")
    if not name or name in {".", ".."}:
        raise ValueError("Choose a file with a normal file name.")
    return name[:120]


def _extract(filename: str, raw: bytes) -> tuple[str, list[dict[str, Any]]]:
    extension = os.path.splitext(filename)[1].casefold()
    if extension not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"That file type is not supported. Choose: {allowed}.")
    if not raw:
        raise ValueError("That file is empty.")
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("Each file must be 8 MB or smaller.")

    pages: list[dict[str, Any]] = []
    if extension == ".pdf":
        try:
            reader = PdfReader(BytesIO(raw), strict=True)
            if reader.is_encrypted:
                raise ValueError("Password-protected PDFs are not supported. Save an unprotected copy first.")
            if len(reader.pages) > MAX_PDF_PAGES:
                raise ValueError(f"PDFs can have up to {MAX_PDF_PAGES} pages.")
            for page_number, page in enumerate(reader.pages, start=1):
                pages.append({"page": page_number, "text": page.extract_text() or ""})
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("CNNbuddy could not read that PDF. Try saving a fresh, unprotected PDF.") from exc
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("This file must be saved as plain UTF-8 text before adding it.") from exc
        pages.append({"page": None, "text": text})

    cleaned = []
    for page in pages:
        text = str(page["text"]).replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
        cleaned.append({"page": page["page"], "text": text.strip()})
    full_text = "\n\n".join(page["text"] for page in cleaned).strip()
    if not full_text:
        raise ValueError("No readable text was found. Scanned-image PDFs need text recognition (OCR), which is not built in.")
    if len(full_text) > MAX_DOCUMENT_CHARS:
        raise ValueError("The extracted text is too large. Keep each document under 500,000 characters.")
    return extension[1:], cleaned


def _split_chunks(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + CHUNK_CHARS, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start + CHUNK_CHARS // 2, end)
                if boundary > start:
                    end = boundary
            content = text[start:end].strip()
            if content:
                chunks.append({"page": page["page"], "text": content})
            if end >= len(text):
                break
            start = max(start + 1, end - CHUNK_OVERLAP)
    return chunks


class KnowledgePackStore:
    """Persists extracted user documents locally and searches chunks with BM25-like scoring.

    Documents are authenticated-encrypted at rest (AES-GCM via
    local_storage_crypto) with the key stored beside the file. Packs written
    before 2026-12-08 as plaintext are re-encrypted the first time they are
    opened.
    """

    def __init__(self, path: str = DATA_PATH):
        self.path = os.path.abspath(path)
        self._lock = threading.RLock()
        self._documents: dict[str, dict[str, Any]] = {}
        self._storage_key: bytes | None = None
        self._load()

    def _key(self) -> bytes:
        if self._storage_key is None:
            self._storage_key = load_or_create_key(self.path)
        return self._storage_key

    def _load(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if not os.path.isfile(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as file:
                saved = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("The saved knowledge pack cannot be read. Back it up before changing the file.") from exc
        if is_envelope(saved):
            saved = load_encrypted_json(self.path, self._key(), purpose="knowledge-pack")
        docs = saved.get("documents", {}) if isinstance(saved, dict) else {}
        if isinstance(docs, dict):
            self._documents = {
                str(doc_id): item for doc_id, item in docs.items()
                if isinstance(item, dict) and isinstance(item.get("pages"), list)
            }
        if isinstance(saved, dict) and isinstance(saved.get("documents"), dict) and not is_envelope(saved):
            # A plaintext pack from before 2026-12-08: encrypt it right away so
            # it does not linger readable on disk. If the directory is not
            # writable the read still succeeds and the next save encrypts.
            try:
                self._save()
            except OSError:
                pass

    def _save(self) -> None:
        payload = {"documents": self._documents}
        save_encrypted_json(self.path, payload, self._key(), purpose="knowledge-pack")

    @staticmethod
    def _summary(doc_id: str, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": doc_id,
            "name": item["name"],
            "type": item["type"],
            "sizeBytes": item["size_bytes"],
            "characterCount": item["character_count"],
            "uploadedAt": item["uploaded_at"],
        }

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._summary(doc_id, item) for doc_id, item in self._documents.items()]

    def add_document(self, filename: str, raw: bytes) -> dict[str, Any]:
        name = _safe_name(filename)
        kind, pages = _extract(name, raw)
        text_length = sum(len(page["text"]) for page in pages)
        chunks = _split_chunks(pages)
        if not chunks:
            raise ValueError("No readable text was found in that file.")
        with self._lock:
            if len(self._documents) >= MAX_DOCUMENTS:
                raise ValueError(f"A knowledge pack can contain up to {MAX_DOCUMENTS} documents.")
            saved_characters = sum(item.get("character_count", 0) for item in self._documents.values())
            if saved_characters + text_length > MAX_TOTAL_CHARS:
                raise ValueError("This knowledge pack has a 2-million-character limit. Remove a document before adding another.")
            doc_id = uuid.uuid4().hex
            item = {
                "name": name,
                "type": kind,
                "size_bytes": len(raw),
                "character_count": text_length,
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
                "pages": pages,
                "chunks": chunks,
            }
            self._documents[doc_id] = item
            self._save()
            return self._summary(doc_id, item)

    def remove_document(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self._documents:
                return False
            self._documents.pop(doc_id)
            self._save()
            return True

    def search(self, query: str, limit: int = 4) -> list[dict[str, Any]]:
        clean_query = str(query or "").strip()[:1000]
        query_terms = {term for term in _tokens(clean_query) if len(term) > 1 and term not in _STOP_WORDS}
        if not query_terms:
            return []
        with self._lock:
            candidates: list[dict[str, Any]] = []
            for doc_id, doc in self._documents.items():
                for chunk in doc.get("chunks", []):
                    terms = _tokens(chunk.get("text", ""))
                    if not terms:
                        continue
                    candidates.append({
                        "doc_id": doc_id, "name": doc["name"], "type": doc["type"],
                        "page": chunk.get("page"), "text": chunk["text"],
                        "terms": terms, "term_set": set(terms), "length": len(terms),
                    })
        if not candidates:
            return []
        document_frequency = {
            term: sum(1 for item in candidates if term in item["term_set"])
            for term in query_terms
        }
        average_length = sum(item["length"] for item in candidates) / len(candidates)
        total = len(candidates)
        normalized_query = " ".join(_tokens(clean_query))
        ranked = []
        for item in candidates:
            term_counts: dict[str, int] = {}
            for term in item["terms"]:
                if term in query_terms:
                    term_counts[term] = term_counts.get(term, 0) + 1
            if not term_counts:
                continue
            score = 0.0
            for term, count in term_counts.items():
                df = document_frequency[term]
                inverse_frequency = math.log(1 + (total - df + 0.5) / (df + 0.5))
                denominator = count + 1.2 * (0.25 + 0.75 * item["length"] / max(average_length, 1))
                score += inverse_frequency * (count * 2.2 / denominator)
            folded_text = item["text"].casefold()
            if len(normalized_query) > 5 and normalized_query in " ".join(_tokens(folded_text)):
                score += 1.0
            if score > 0:
                item["score"] = score
                ranked.append(item)
        ranked.sort(key=lambda item: (-item["score"], item["name"], item["page"] or 0))
        result = []
        seen = set()
        for item in ranked:
            marker = (item["doc_id"], item["page"], item["text"][:100])
            if marker in seen:
                continue
            seen.add(marker)
            result.append({
                "documentId": item["doc_id"],
                "source": item["name"],
                "page": item["page"],
                "excerpt": item["text"],
                "score": round(item["score"], 3),
            })
            if len(result) >= max(1, min(int(limit), 6)):
                break
        return result


STORE = KnowledgePackStore()
