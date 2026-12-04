import pytest
from langchain_core.documents import Document

import src.ingestion as ingestion
from src.ingestion import ingest_document


def test_ingest_document_rejects_missing_file():
    with pytest.raises(FileNotFoundError):
        ingest_document("does-not-exist.pdf")


def test_ingest_document_rejects_non_pdf(tmp_path):
    file_path = tmp_path / "notes.txt"
    file_path.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="Only PDF files are supported"):
        ingest_document(str(file_path))


class _Page:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


class _PDF:
    def __init__(self, pages):
        self.pages = pages

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


def test_load_pdf_keeps_filename_and_page_not_local_path(monkeypatch, tmp_path):
    pdf_path = tmp_path / "notes.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(
        ingestion.pdfplumber,
        "open",
        lambda path: _PDF([_Page("Hello lab"), _Page("   "), _Page(None)]),
    )

    docs = ingestion.load_pdf_with_metadata(str(pdf_path), source_name="notes.pdf")

    assert len(docs) == 1
    assert docs[0].page_content == "Hello lab"
    assert docs[0].metadata == {"source": "notes.pdf", "page": 1}


def test_split_falls_back_when_semantic_chunking_fails(monkeypatch):
    class _Boom:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("no embedding model")

    monkeypatch.setattr(ingestion, "SemanticChunker", _Boom)
    docs = [
        Document(
            page_content="alpha " * 80,
            metadata={"source": "a.pdf", "page": 1},
        )
    ]

    chunks = ingestion.split_documents(docs, embeddings=object())

    assert chunks
    assert "alpha" in chunks[0].page_content


def test_delete_source_chunks_removes_matching_ids():
    class _Store:
        def __init__(self):
            self.deleted = None

        def get(self, where=None):
            assert where == {"source": "a.pdf"}
            return {"ids": ["a"]}

        def delete(self, ids=None):
            self.deleted = ids

    store = _Store()
    assert ingestion.delete_source_chunks(store, "a.pdf") == 1
    assert store.deleted == ["a"]
