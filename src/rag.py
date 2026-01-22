"""
Core RAG pipeline: retrieval, prompt rendering, and LLM abstraction.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.embeddings import Embedder
from src.ingestion import Chunk
from src.vectorstore import VectorStore


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load YAML config with a safe default if file is missing."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing config file at {config_path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class LLMClient:
    """Interface for LLM providers."""

    def generate(self, prompt: str, question: str, context_blocks: List[Dict[str, Any]]) -> str:
        raise NotImplementedError


class MockLLMClient(LLMClient):
    """
    Deterministic mock that stitches together the retrieved context.
    Helpful for learning and for offline demos.
    """

    def generate(self, prompt: str, question: str, context_blocks: List[Dict[str, Any]]) -> str:
        if not context_blocks:
            return "I don't know based on the provided documents."
        sentences = []
        for block in context_blocks:
            citation = f"[source: {block['doc_id']} | chunk: {block['chunk_id']}]"
            sentences.append(f"{block['text']} {citation}")
        joined = " ".join(sentences)
        answer = f"{joined}"
        return answer


class OpenAIClient(LLMClient):
    """Optional OpenAI client; instantiated only when a key is available."""

    def __init__(self, model: str) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except Exception as exc:  # pragma: no cover - import guard
            raise ImportError("openai package not installed. Install with [openai] extra.") from exc
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set; cannot use OpenAI provider.")
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, prompt: str, question: str, context_blocks: List[Dict[str, Any]]) -> str:
        messages = [
            {"role": "system", "content": "You answer using only provided context with citations."},
            {"role": "user", "content": prompt},
        ]
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.1,
        )
        return response.choices[0].message.content or ""


class RAGPipeline:
    """Coordinates embeddings, retrieval, prompt rendering, and LLM generation."""

    def __init__(
        self,
        config: Dict[str, Any],
        embedder: Optional[Embedder] = None,
        vectorstore: Optional[VectorStore] = None,
        template_path: str = "prompts/qa_with_citations.jinja",
    ) -> None:
        self.config = config
        embed_model = config.get("embedding_model_name")
        self.embedder = embedder or Embedder(embed_model)
        qcfg = config.get("qdrant", {})
        self.vectorstore = vectorstore or VectorStore(
            host=qcfg.get("host", "localhost"),
            port=int(qcfg.get("port", 6333)),
            collection_name=qcfg.get("collection_name", "rag_starter_chunks"),
        )
        llm_provider = (config.get("llm") or {}).get("provider", "mock")
        llm_model = (config.get("llm") or {}).get("model", "gpt-4o-mini")
        self.llm = self._init_llm(llm_provider, llm_model)
        template_dir = str(Path(template_path).parent)
        template_file = Path(template_path).name
        self.jinja_env = Environment(
            loader=FileSystemLoader(template_dir),
            autoescape=select_autoescape(disabled_extensions=("jinja",)),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self.template = self.jinja_env.get_template(template_file)

    def _init_llm(self, provider: str, model: str) -> LLMClient:
        if provider == "openai" and os.getenv("OPENAI_API_KEY"):
            try:
                return OpenAIClient(model=model)
            except Exception as exc:  # pragma: no cover - optional path
                print(f"Falling back to mock LLM because OpenAI init failed: {exc}")
        return MockLLMClient()

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Embed query then search the vector store."""
        k = top_k or int(self.config.get("retrieval", {}).get("top_k", 4))
        query_vec = self.embedder.embed_query(question)
        return self.vectorstore.search(query_vector=query_vec, top_k=k)

    def build_context(
        self, retrieved: List[Dict[str, Any]], max_context_chars: int
    ) -> List[Dict[str, Any]]:
        """Deduplicate by chunk_id and truncate to a character budget."""
        seen = set()
        context: List[Dict[str, Any]] = []
        total_chars = 0
        for item in retrieved:
            chunk_id = item.get("chunk_id")
            if not chunk_id or chunk_id in seen:
                continue
            text = item.get("text", "")
            candidate_len = len(text)
            if total_chars + candidate_len > max_context_chars:
                break
            seen.add(chunk_id)
            total_chars += candidate_len
            context.append(item)
        return context

    def render_prompt(self, question: str, context_blocks: List[Dict[str, Any]]) -> str:
        generation_style = self.config.get("generation", {}).get("answer_style", "concise")
        return self.template.render(
            question=question,
            context_blocks=context_blocks,
            generation_style=generation_style,
        )

    def generate_answer(
        self, question: str, top_k: Optional[int] = None, return_prompt: bool = False
    ) -> Dict[str, Any]:
        retrieved = self.retrieve(question, top_k=top_k)
        max_ctx = int(self.config.get("generation", {}).get("max_context_chars", 2000))
        context_blocks = self.build_context(retrieved, max_context_chars=max_ctx)
        prompt = self.render_prompt(question, context_blocks)
        raw_answer = self.llm.generate(prompt=prompt, question=question, context_blocks=context_blocks)
        require_citations = bool(self.config.get("generation", {}).get("require_citations", True))
        if require_citations and "[" not in raw_answer:
            # Add a gentle reminder if provider omits citations.
            raw_answer += " [source: unknown | chunk: unknown]"
        sources = []
        for item in retrieved:
            sources.append(
                {
                    "doc_id": item.get("doc_id"),
                    "chunk_id": item.get("chunk_id"),
                    "score": item.get("score"),
                    "text": item.get("text", ""),
                }
            )
        response = {
            "answer": raw_answer,
            "sources": sources,
        }
        if return_prompt:
            response["prompt"] = prompt
        return response
