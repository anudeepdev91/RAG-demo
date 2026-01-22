"""
FastAPI entrypoint exposing ingestion and query endpoints for the RAG pipeline.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.embeddings import Embedder
from src.ingestion import build_chunks
from src.rag import RAGPipeline, load_config
from src.vectorstore import VectorStore

CONFIG_PATH = os.getenv("RAG_CONFIG_PATH", "configs/config.yaml")
DOCS_PATH = os.getenv("RAG_DOCS_PATH", "data/docs")


class QueryRequest(BaseModel):
    question: str = Field(..., description="User question")
    top_k: Optional[int] = Field(None, description="Override retrieval top_k")


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


class IngestResponse(BaseModel):
    docs: int
    chunks: int


def create_app() -> FastAPI:
    config = load_config(CONFIG_PATH)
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

    app = FastAPI(title=config.get("project_name", "rag-demo"))

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/ingest", response_model=IngestResponse)
    def ingest() -> IngestResponse:
        try:
            chunks = build_chunks(DOCS_PATH, config)
            vectors = embedder.embed_texts([c.text for c in chunks])
            vectorstore.upsert_chunks(chunks, vectors)
            return IngestResponse(docs=len({c.doc_id for c in chunks}), chunks=len(chunks))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        try:
            result = pipeline.generate_answer(question=req.question, top_k=req.top_k)
            return QueryResponse(**result)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
