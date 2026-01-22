"""
Lightweight evaluation runner. Uses ragas if installed; otherwise a simple heuristic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.rag import RAGPipeline, load_config


def load_golden(path: str = "data/eval/golden_qa.jsonl") -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data.append(json.loads(line))
    return data


def heuristic_eval(example: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """Simple checks when ragas is not available."""
    answer = result.get("answer", "")
    sources = result.get("sources", [])
    return {
        "question": example.get("question"),
        "answer_nonempty": bool(answer.strip()),
        "citation_present": "[" in answer,
        "retrieved_anything": len(sources) > 0,
        "expected_sources": example.get("expected_sources", []),
        "used_sources": [s.get("doc_id") for s in sources if s.get("doc_id")],
    }


def run_eval(
    pipeline: Optional[RAGPipeline] = None,
    config_path: str = "configs/config.yaml",
    dataset_path: str = "data/eval/golden_qa.jsonl",
) -> Dict[str, Any]:
    config = load_config(config_path)
    pipe = pipeline or RAGPipeline(config=config)
    dataset = load_golden(dataset_path)
    results: List[Dict[str, Any]] = []
    for example in dataset:
        qa = pipe.generate_answer(question=example["question"])
        results.append(heuristic_eval(example, qa))

    report: Dict[str, Any] = {"total": len(results), "results": results}

    # Optional ragas integration
    try:  # pragma: no cover - optional dependency
        from ragas import evaluate
        from ragas.metrics import context_relevancy, faithfulness
        from datasets import Dataset  # type: ignore

        ragas_inputs = {
            "question": [d["question"] for d in dataset],
            "answer": [r.get("answer", "") for r in results],
            "contexts": [[src.get("text", "") for src in r.get("sources", [])] for r in results],
            "ground_truth": [d.get("expected_answer", "") for d in dataset],
        }
        ragas_ds = Dataset.from_dict(ragas_inputs)
        ragas_scores = evaluate(ragas_ds, metrics=[faithfulness, context_relevancy])
        report["ragas"] = ragas_scores.to_pandas().to_dict(orient="list")
    except Exception as exc:
        report["ragas"] = f"Skipped ragas evaluation: {exc}"

    return report
