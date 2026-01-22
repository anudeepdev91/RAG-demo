"""
Qdrant vector store wrapper for creating collections, upserting chunks, and searching.
"""

from __future__ import annotations

from typing import Any, Dict, List

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from src.ingestion import Chunk


class VectorStore:
    """Lightweight Qdrant helper to keep vector logic contained."""

    def __init__(self, host: str, port: int, collection_name: str) -> None:
        try:
            self.client = QdrantClient(host=host, port=port)
            self.client.get_health()
        except Exception as exc:  # pragma: no cover - connectivity errors
            raise ConnectionError(
                f"Could not reach Qdrant at {host}:{port}. Is it running?"
            ) from exc
        self.collection_name = collection_name

    def create_collection_if_missing(self, vector_dim: int) -> None:
        """Create collection with cosine distance if it does not exist."""
        existing = self.client.get_collections().collections
        names = {c.name for c in existing}
        if self.collection_name in names:
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=qm.VectorParams(size=vector_dim, distance=qm.Distance.COSINE),
        )

    def upsert_chunks(self, chunks: List[Chunk], vectors: List[List[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Number of chunks and vectors must match")
        points = []
        for chunk, vector in zip(chunks, vectors):
            points.append(
                qm.PointStruct(
                    id=chunk.chunk_id,
                    vector=vector,
                    payload={
                        "doc_id": chunk.doc_id,
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.text,
                        "metadata": chunk.metadata,
                    },
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)

    def search(self, query_vector: List[float], top_k: int = 4) -> List[Dict[str, Any]]:
        """Search Qdrant and return payload-rich results."""
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        formatted: List[Dict[str, Any]] = []
        for hit in results:
            payload = hit.payload or {}
            formatted.append(
                {
                    "doc_id": payload.get("doc_id"),
                    "chunk_id": payload.get("chunk_id"),
                    "text": payload.get("text", ""),
                    "metadata": payload.get("metadata", {}),
                    "score": hit.score,
                }
            )
        return formatted
