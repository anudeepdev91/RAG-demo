# rag-demo

Beginner-friendly yet realistic Retrieval Augmented Generation (RAG) starter that runs locally with Qdrant, SentenceTransformers, and a mock LLM (with optional OpenAI). The goal is to show the full flow end-to-end without needing real data or cloud accounts.

## Architecture
```
docs (txt/md or synthetic) --> ingestion/clean --> chunking (RecursiveCharacterTextSplitter)
   --> embeddings (SentenceTransformers) --> Qdrant vector DB
   --> retrieval --> prompt (Jinja) --> LLM (mock/OpenAI) --> answer + citations
   --> eval (heuristic or ragas) on golden QA
```

## Repo Layout
- `configs/config.yaml` — core settings (models, chunking, retrieval, generation, llm).
- `prompts/qa_with_citations.jinja` — prompt template used by the pipeline.
- `src/ingestion.py` — load documents (or synthesize), clean, chunk.
- `src/embeddings.py` — SentenceTransformers embedder with batching.
- `src/vectorstore.py` — Qdrant wrapper for collection, upsert, search.
- `src/rag.py` — RAGPipeline with retrieval, prompt render, and LLM abstraction (mock + optional OpenAI).
- `src/api.py` — FastAPI app with `/health`, `/ingest`, `/query`.
- `src/eval.py` — offline evaluation against `data/eval/golden_qa.jsonl`.
- `scripts/ingest.py` — CLI to ingest + index.
- `scripts/query.py` — CLI to ask a question via the pipeline.
- `scripts/run_eval.py` — CLI to run evaluation and store `data/eval/report.json`.
- `data/docs/` — put your `.txt`/`.md` docs here (can be empty).
- `data/eval/golden_qa.jsonl` — small starter QA set.

## Quickstart
1) Install dependencies (Python 3.11+):
```
pip install -e .
```

2) Start Qdrant locally (Docker):
```
docker run -p 6333:6333 qdrant/qdrant
```

3) Ingest documents (uses `data/docs/` or synthetic if empty):
```
python scripts/ingest.py
```

4) Run the API:
```
uvicorn src.api:app --reload
```

5) Query via curl (or use `scripts/query.py "your question"`):
```
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this project about?"}'
```

6) Run evaluation:
```
python scripts/run_eval.py
```

## LLM Provider
- Default: `mock` (no keys needed). Produces deterministic answers with citations.
- Optional: set `OPENAI_API_KEY` and `LLM_PROVIDER=openai` to call OpenAI (model from `config.yaml`).

## Extending
- Chunking: adjust `chunk_size`/`chunk_overlap` in `configs/config.yaml`.
- Embeddings: change `embedding_model_name` (any SentenceTransformers model).
- Vector DB: tweak Qdrant host/port/collection in config; wrapper is isolated in `vectorstore.py`.
- Prompts: edit `prompts/qa_with_citations.jinja`.
- LLMs: implement another `LLMClient` subclass in `src/rag.py` and wire via config/env.

## Notes
- Everything runs from repo root. No side effects on import.
- Uses only LangChain text splitters; everything else is hand-rolled for clarity.
- Synthetic docs kick in automatically when `data/docs/` is empty, so you can run end-to-end immediately.
