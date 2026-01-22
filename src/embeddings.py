"""
SentenceTransformers embedder with simple batching helpers.
"""

from __future__ import annotations

from typing import Iterable, List

from sentence_transformers import SentenceTransformer


class Embedder:
    """Wrapper around SentenceTransformer with small batching to avoid spikes."""

    def __init__(self, model_name: str) -> None:
        self.model = SentenceTransformer(model_name)

    @staticmethod
    def _batch(iterable: Iterable[str], batch_size: int) -> Iterable[List[str]]:
        batch: List[str] = []
        for item in iterable:
            batch.append(item)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Embed a list of texts into vectors."""
        vectors: List[List[float]] = []
        for batch in self._batch(texts, batch_size):
            embeddings = self.model.encode(batch, show_progress_bar=False).tolist()
            vectors.extend(embeddings)
        return vectors

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query."""
        return self.model.encode([query], show_progress_bar=False)[0].tolist()
