import os
import sys

if __package__ in (None, ""):
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)

from typing import Dict, List, Optional

import pdfplumber
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHROMA_PERSIST_DIRECTORY, CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL
from src.vectorstore import get_chroma_vectorstore


def load_pdf_with_metadata(file_path: str, source_name: Optional[str] = None) -> List[Document]:
    """Load PDF pages. Citations keep the filename and page, not a local path."""
    documents = []
    filename = source_name or os.path.basename(file_path)

    try:
        with pdfplumber.open(file_path) as pdf:
            for index, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text and text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": filename,
                                "page": index + 1,
                            },
                        )
                    )
    except Exception as exc:
        print(f"Error loading PDF with pdfplumber: {exc}")
        raise

    return documents


def split_documents(documents: List[Document], embeddings) -> List[Document]:
    """Split on semantic boundaries, with a fixed-window fallback.

    CHUNK_SIZE and CHUNK_OVERLAP apply only to the fallback splitter.
    SemanticChunker does not take a fixed window.
    """
    try:
        print("Splitting documents with semantic chunking...")
        text_splitter = SemanticChunker(
            embeddings,
            breakpoint_threshold_type="percentile",
        )
        chunks = text_splitter.split_documents(documents)
        if chunks:
            return chunks
        print("Semantic chunking returned no chunks. Using the recursive splitter.")
    except Exception as exc:
        print(f"Semantic chunking failed ({exc}). Using the recursive splitter.")

    fallback = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return fallback.split_documents(documents)


def delete_source_chunks(vectorstore, filename: str) -> int:
    """Delete chunks previously stored for this filename. Returns how many."""
    existing = vectorstore.get(where={"source": filename}) or {}
    ids = existing.get("ids") or []
    if ids:
        vectorstore.delete(ids=ids)
    return len(ids)


def _ingest_document_with_resources(
    file_path: str,
    embeddings,
    vectorstore,
    source_name: Optional[str] = None,
) -> Dict[str, int]:
    """Ingest one PDF using embeddings and a vector store that already exist."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    if not file_path.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported for ingestion.")

    print(f"--- Starting ingestion for {file_path} ---")
    filename = source_name or os.path.basename(file_path)

    print("Loading document...")
    raw_docs = load_pdf_with_metadata(file_path, source_name=filename)
    if not raw_docs:
        raise ValueError("No extractable text found in the PDF.")
    print(f"Loaded {len(raw_docs)} pages.")

    chunks = split_documents(raw_docs, embeddings)
    print(f"Created {len(chunks)} chunks.")

    print(f"Upserting to ChromaDB at {CHROMA_PERSIST_DIRECTORY}...")
    removed = delete_source_chunks(vectorstore, filename)
    if removed:
        print(f"Removed {removed} existing chunks for {filename}.")

    ids = []
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
        ids.append(f"{filename}:{chunk.metadata.get('page', 'na')}:{idx}")

    vectorstore.add_documents(chunks, ids=ids)
    print("Ingestion complete.")
    return {"pages": len(raw_docs), "chunks": len(chunks)}


def ingest_document(file_path: str, source_name: Optional[str] = None) -> Dict[str, int]:
    """Ingest one PDF into the local Chroma collection."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    if not file_path.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported for ingestion.")

    print(f"Initializing embeddings: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    print(f"Connecting to ChromaDB at {CHROMA_PERSIST_DIRECTORY}...")
    vectorstore = get_chroma_vectorstore(embeddings, allow_repair=True)
    return _ingest_document_with_resources(
        file_path=file_path,
        embeddings=embeddings,
        vectorstore=vectorstore,
        source_name=source_name,
    )


def ingest_documents(file_paths: List[str], source_names: Optional[List[str]] = None) -> Dict[str, object]:
    """Ingest several PDFs, loading the embedding model and Chroma once."""
    if not file_paths:
        return {"ingested": [], "failed": [], "total_chunks": 0}

    if source_names and len(source_names) != len(file_paths):
        raise ValueError("source_names length must match file_paths length.")

    print(f"Initializing embeddings once for batch: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    print(f"Connecting to ChromaDB once for batch at {CHROMA_PERSIST_DIRECTORY}...")
    vectorstore = get_chroma_vectorstore(embeddings, allow_repair=True)

    ingested = []
    failed = []
    total_chunks = 0

    for idx, file_path in enumerate(file_paths):
        source_name = source_names[idx] if source_names else None
        try:
            stats = _ingest_document_with_resources(
                file_path=file_path,
                embeddings=embeddings,
                vectorstore=vectorstore,
                source_name=source_name,
            )
            total_chunks += stats["chunks"]
            ingested.append(
                {
                    "file_path": file_path,
                    "source": source_name or os.path.basename(file_path),
                    "pages": stats["pages"],
                    "chunks": stats["chunks"],
                }
            )
        except Exception as exc:
            failed.append(
                {
                    "file_path": file_path,
                    "source": source_name or os.path.basename(file_path),
                    "error": str(exc),
                }
            )

    return {"ingested": ingested, "failed": failed, "total_chunks": total_chunks}


def clear_vectorstore() -> int:
    """Remove every document from the current Chroma collection."""
    print(f"Initializing embeddings for clear operation: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = get_chroma_vectorstore(embeddings, allow_repair=True)
    data = vectorstore.get()
    ids = data.get("ids", []) if data else []
    if ids:
        vectorstore.delete(ids=ids)
    print(f"Cleared vector store documents: {len(ids)}")
    return len(ids)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.ingestion <path_to_pdf>")
        raise SystemExit(2)
    try:
        stats = ingest_document(sys.argv[1])
    except (FileNotFoundError, ValueError) as exc:
        print(exc)
        raise SystemExit(1) from exc
    print(f"Pages: {stats['pages']}. Chunks: {stats['chunks']}.")
