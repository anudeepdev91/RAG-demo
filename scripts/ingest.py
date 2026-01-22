"""
CLI to ingest documents, chunk, embed, and upsert into Qdrant.
"""

from __future__ import annotations

import argparse

from src.embeddings import Embedder
from src.ingestion import build_chunks
from src.rag import load_config
from src.vectorstore import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest docs into Qdrant.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file.")
    parser.add_argument("--docs", default="data/docs", help="Path to docs folder.")
    args = parser.parse_args()

    config = load_config(args.config)
    embedder = Embedder(config["embedding_model_name"])
    vector_cfg = config.get("qdrant", {})
    vectorstore = VectorStore(
        host=vector_cfg.get("host", "localhost"),
        port=int(vector_cfg.get("port", 6333)),
        collection_name=vector_cfg.get("collection_name", "rag_starter_chunks"),
    )
    vectorstore.create_collection_if_missing(
        vector_dim=embedder.model.get_sentence_embedding_dimension()
    )

    chunks = build_chunks(args.docs, config)
    vectors = embedder.embed_texts([c.text for c in chunks])
    vectorstore.upsert_chunks(chunks, vectors)

    print(f"Ingested {len({c.doc_id for c in chunks})} docs, {len(chunks)} chunks.")


if __name__ == "__main__":
    main()
