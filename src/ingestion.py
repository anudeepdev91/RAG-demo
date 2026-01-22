"""
Utilities for loading raw documents, cleaning text, and producing chunks.
Synthetic documents are generated when the docs folder is empty so that the
end-to-end flow always works for learners.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Document:
    """A raw document with optional metadata."""

    doc_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """A chunked piece of a document."""

    chunk_id: str
    doc_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def clean_text(text: str) -> str:
    """Lightweight cleaning to normalize whitespace and strip control chars."""
    text = re.sub(r"\s+", " ", text.strip())
    return text


def _load_file(path: Path) -> Document:
    text = path.read_text(encoding="utf-8", errors="ignore")
    cleaned = clean_text(text)
    return Document(
        doc_id=path.stem,
        text=cleaned,
        metadata={"source_path": str(path)},
    )


def _synthetic_documents() -> List[Document]:
    """Provide small synthetic docs so the pipeline runs out-of-the-box."""
    docs = [
        Document(
            doc_id="synthetic_project_overview",
            text=(
                "rag-demo is a learning project that demonstrates an "
                "end-to-end Retrieval Augmented Generation workflow. It covers "
                "ingestion, chunking, embeddings with SentenceTransformers, vector "
                "search with Qdrant, prompting with Jinja, and a mock or OpenAI LLM."
            ),
            metadata={"synthetic": True},
        ),
        Document(
            doc_id="synthetic_tools",
            text=(
                "The starter uses Qdrant as a local vector database, with a "
                "SentenceTransformers embedding model. The pipeline retrieves the "
                "top chunks, renders a prompt with citations, and produces an answer."
            ),
            metadata={"synthetic": True},
        ),
    ]
    return docs


def load_documents_from_folder(folder: str) -> List[Document]:
    """
    Load .txt or .md documents from a folder. If none exist, return synthetic docs.
    """
    folder_path = Path(folder)
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")

    docs: List[Document] = []
    for path in folder_path.glob("**/*"):
        if path.is_dir():
            continue
        if path.suffix.lower() not in {".txt", ".md"}:
            continue
        docs.append(_load_file(path))

    if not docs:
        print("No docs found; using synthetic examples.")
        docs = _synthetic_documents()

    return docs


def chunk_documents(
    docs: List[Document], chunk_size: int, chunk_overlap: int
) -> List[Chunk]:
    """
    Split documents into overlapping chunks using a recursive splitter.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks: List[Chunk] = []
    for doc in docs:
        splits = splitter.split_text(doc.text)
        for i, piece in enumerate(splits):
            chunk_id = f"{doc.doc_id}::chunk_{i}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    text=piece,
                    metadata={**doc.metadata, "chunk_index": i},
                )
            )
    return chunks


def build_chunks(folder: str, config: Dict[str, Any]) -> List[Chunk]:
    """Convenience helper to load docs, clean, and chunk according to config."""
    docs = load_documents_from_folder(folder)
    for doc in docs:
        doc.text = clean_text(doc.text)
    chunk_cfg = config.get("chunking", {})
    chunk_size = int(chunk_cfg.get("chunk_size", 600))
    chunk_overlap = int(chunk_cfg.get("chunk_overlap", 120))
    return chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
