"""
CLI for ad-hoc querying of the RAG pipeline.
"""

from __future__ import annotations

import argparse
import sys

from src.embeddings import Embedder
from src.rag import RAGPipeline, load_config
from src.vectorstore import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the RAG pipeline.")
    parser.add_argument("question", nargs="?", help="Question to ask.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file.")
    args = parser.parse_args()

    question = args.question or input("Enter your question: ").strip()
    if not question:
        print("No question provided.")
        sys.exit(1)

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

    pipeline = RAGPipeline(config=config, embedder=embedder, vectorstore=vectorstore)
    result = pipeline.generate_answer(question=question)

    print("\nAnswer:\n--------")
    print(result["answer"])
    print("\nSources:\n--------")
    for src in result.get("sources", []):
        score = src.get("score")
        score_str = f"{score:.4f}" if score is not None else "n/a"
        print(f"- doc: {src.get('doc_id')} chunk: {src.get('chunk_id')} score: {score_str}")


if __name__ == "__main__":
    main()
