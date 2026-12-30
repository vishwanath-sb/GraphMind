"""Live Ragas evaluation runner for GraphMind's GraphRAG pipeline.

Evaluates `ChatService.answer_question()` against a live Neo4j knowledge graph
using the golden dataset in `backend/eval/golden_dataset.json` and the selected
Ragas metrics (plus a custom `DiscreteMetric` for citation/graph grounding).

Usage (inside Docker backend container):
    python -m eval.run_ragas_eval --mode hybrid
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Literal

# Allow running either as `python -m eval.run_ragas_eval` or directly as a script
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from pydantic import BaseModel, Field
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    ContextEntityRecall,
    FactualCorrectness,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)
from ragas.metrics.discrete import DiscreteMetric

from app.core.llm import get_chat_model, get_embeddings_model
from app.database.neo4j import neo4j_client
from app.schemas.chat import ChatResponse, RetrievalMode
from app.services.chat_service import ChatService

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = EVAL_DIR / "golden_dataset.json"
DEFAULT_OUTPUT_PATH = EVAL_DIR / "results.json"


CITATION_GROUNDING_PROMPT = """You are evaluating a GraphRAG assistant answer for citation accuracy and graph-grounding quality.

Question:
{user_input}

Assistant Response:
{response}

Retrieved Context:
{retrieved_contexts}

Reference Answer:
{reference}

Grade the response strictly on whether:
1. Claims are grounded in the retrieved document excerpts or knowledge graph facts (no unsupported fabrication).
2. Supporting document filenames or page numbers are cited accurately when present in context.
3. Multi-hop relationships/ownership facts are accurately stated.

Return ONLY one label:
- "pass": All key claims are grounded in retrieved context AND at least one accurate source citation is provided.
- "partial": Key claims are mostly grounded, but citations are missing/incomplete or a minor detail is imprecise.
- "fail": Contains hallucinated/unsupported claims, wrong citations, or misses the core answer despite relevant context.
"""


def build_retrieved_contexts(chat_response: ChatResponse) -> list[str]:
    """Flatten document citations and graph facts into context strings for Ragas."""
    contexts: list[str] = []

    for c in chat_response.citations:
        page_label = f"p.{c.page_number}" if c.page_number is not None else "p.?"
        contexts.append(f"[Document: {c.filename} {page_label}] {c.excerpt}")

    for gf in chat_response.graph_facts:
        src = f" (source: {gf.filename})" if gf.filename else ""
        ev = f" | evidence: {gf.evidence}" if gf.evidence else ""
        contexts.append(
            f"[GraphFact] {gf.source} --[{gf.relationship}]--> {gf.target}{src}{ev}"
        )

    return contexts


def build_metrics() -> list[Any]:
    """Instantiate the selected built-in Ragas metrics plus the custom DiscreteMetric."""
    citation_metric = DiscreteMetric(
        name="citation_and_graph_grounding",
        prompt=CITATION_GROUNDING_PROMPT,
        allowed_values=["pass", "partial", "fail"],
    )

    return [
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        ContextEntityRecall(),
        FactualCorrectness(),
        citation_metric,
    ]


async def collect_samples(
    dataset_items: list[dict[str, Any]],
    retrieval_mode: RetrievalMode,
    top_k: int,
) -> tuple[list[SingleTurnSample], list[dict[str, Any]]]:
    """Run live GraphMind QA over every golden dataset question."""
    chat_service = ChatService()
    samples: list[SingleTurnSample] = []
    raw_records: list[dict[str, Any]] = []

    await neo4j_client.connect()
    try:
        async with neo4j_client.driver.session() as session:
            for item in dataset_items:
                question = item["question"]
                reference = item["reference"]
                print(f"[{item['id']}] Asking ({retrieval_mode.value}): {question}")

                resp = await chat_service.answer_question(
                    session=session,
                    question=question,
                    top_k=top_k,
                    retrieval_mode=retrieval_mode,
                )
                contexts = build_retrieved_contexts(resp)

                samples.append(
                    SingleTurnSample(
                        user_input=question,
                        response=resp.answer,
                        retrieved_contexts=contexts,
                        reference=reference,
                    )
                )
                raw_records.append(
                    {
                        "id": item["id"],
                        "category": item.get("category", ""),
                        "question": question,
                        "reference": reference,
                        "expected_sources": item.get("expected_sources", []),
                        "answer": resp.answer,
                        "actual_sources": sorted({c.filename for c in resp.citations}),
                        "num_citations": len(resp.citations),
                        "num_graph_facts": len(resp.graph_facts),
                    }
                )
    finally:
        await neo4j_client.close()

    return samples, raw_records


class CitationGrade(BaseModel):
    value: Literal["pass", "partial", "fail"] = Field(
        description="Strict grounding and citation grade."
    )
    reason: str = Field(description="Brief justification citing evidence.")


def _score_discrete_metric(
    prompt_template: str,
    sample: SingleTurnSample,
    chat_model: Any,
) -> dict[str, Any]:
    """Score a single sample using structured output with the DiscreteMetric rubric."""
    ctx_text = "\n".join(sample.retrieved_contexts or [])
    prompt = prompt_template.format(
        user_input=sample.user_input,
        response=sample.response,
        retrieved_contexts=ctx_text,
        reference=sample.reference,
    )
    structured_llm = chat_model.with_structured_output(CitationGrade)
    result: CitationGrade = structured_llm.invoke(prompt)
    return {"value": result.value, "reason": result.reason}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live Ragas evaluation on GraphMind.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to golden dataset JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write evaluation results JSON.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=["hybrid", "vector", "graph"],
        help="GraphMind retrieval mode to evaluate.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-K retrieval parameter.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run lean metrics only (Faithfulness, FactualCorrectness, ContextEntityRecall, citation_and_graph_grounding) to save quota and avoid Gemini n=3 errors.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=90,
        help="Per-job timeout in seconds for Ragas evaluate().",
    )
    args = parser.parse_args()

    dataset_items = json.loads(args.dataset.read_text(encoding="utf-8"))
    retrieval_mode = RetrievalMode(args.mode)

    print(f"Loaded {len(dataset_items)} golden questions from {args.dataset}")
    samples, raw_records = asyncio.run(
        collect_samples(dataset_items, retrieval_mode=retrieval_mode, top_k=args.top_k)
    )

    raw_chat_model = get_chat_model(temperature=0.0)
    judge_llm = LangchainLLMWrapper(raw_chat_model)
    judge_embeddings = LangchainEmbeddingsWrapper(get_embeddings_model())

    # Built-in metrics run through ragas.evaluate() with conservative concurrency
    # to avoid Gemini rate-limit timeouts.
    if args.fast:
        builtin_metrics = [
            Faithfulness(),
            ContextEntityRecall(),
            FactualCorrectness(),
        ]
    else:
        builtin_metrics = [
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
            ContextEntityRecall(),
            FactualCorrectness(),
        ]
    eval_dataset = EvaluationDataset(samples=samples)

    print(f"Running Ragas built-in metrics ({len(builtin_metrics)} metrics, timeout={args.timeout}s)...")
    eval_result = evaluate(
        dataset=eval_dataset,
        metrics=builtin_metrics,
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=RunConfig(max_workers=2, timeout=args.timeout),
        show_progress=True,
    )

    df = eval_result.to_pandas()
    metric_cols = [
        c
        for c in df.columns
        if c not in {"user_input", "response", "retrieved_contexts", "reference"}
    ]

    summary: dict[str, float | None] = {}
    for col in metric_cols:
        series = df[col].dropna()
        summary[col] = round(float(series.mean()), 4) if len(series) else None

    # Score custom DiscreteMetric rubric per sample using a fresh chat model
    # (Ragas's ResponseRelevancy mutates `n=3` on the wrapped model instance).
    print("Running custom DiscreteMetric (citation_and_graph_grounding)...")
    citation_chat_model = get_chat_model(temperature=0.0)
    discrete_counts: dict[str, int] = {"pass": 0, "partial": 0, "fail": 0}
    per_sample: list[dict[str, Any]] = []

    for idx, (sample, rec) in enumerate(zip(samples, raw_records)):
        row_scores = {
            col: (None if df.iloc[idx][col] != df.iloc[idx][col] else round(float(df.iloc[idx][col]), 4))
            for col in metric_cols
        }
        try:
            disc = _score_discrete_metric(CITATION_GROUNDING_PROMPT, sample, citation_chat_model)
        except Exception as exc:
            disc = {"value": "error", "reason": str(exc)}
        if disc["value"] in discrete_counts:
            discrete_counts[disc["value"]] += 1

        per_sample.append(
            {
                **rec,
                "scores": row_scores,
                "citation_and_graph_grounding": disc,
            }
        )

    output_payload = {
        "retrieval_mode": retrieval_mode.value,
        "top_k": args.top_k,
        "num_samples": len(samples),
        "summary_averages": summary,
        "citation_and_graph_grounding_counts": discrete_counts,
        "samples": per_sample,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")

    print("\n=== RAGAS EVALUATION SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"  citation_and_graph_grounding: {discrete_counts}")
    print(f"\nSaved full report to {args.output}")


if __name__ == "__main__":
    main()
