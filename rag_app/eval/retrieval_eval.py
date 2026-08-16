from __future__ import annotations

import math

from rag_app.eval.schemas import EvalCase, RetrievedContext, RetrievalMetrics


def evaluate_retrieval(case: EvalCase, contexts: list[RetrievedContext], k: int) -> RetrievalMetrics:
    top_contexts = contexts[:k]
    relevance = [_is_relevant(context.source, case.expected_sources) for context in top_contexts]
    hits = sum(1 for item in relevance if item)
    expected = len(case.expected_sources)

    return RetrievalMetrics(
        hits=hits,
        expected=expected,
        recall_at_k=hits / expected if expected else 0.0,
        precision_at_k=hits / k if k else 0.0,
        mrr=_mrr(contexts, case.expected_sources),
        ndcg_at_k=_ndcg(relevance, ideal_hits=min(expected, k)),
    )


def _is_relevant(source: str, expected_sources: tuple[str, ...]) -> bool:
    return any(expected in source for expected in expected_sources)


def _mrr(contexts: list[RetrievedContext], expected_sources: tuple[str, ...]) -> float:
    for index, context in enumerate(contexts, start=1):
        if _is_relevant(context.source, expected_sources):
            return 1.0 / index
    return 0.0


def _ndcg(relevance: list[bool], ideal_hits: int) -> float:
    dcg = sum((1.0 if relevant else 0.0) / math.log2(index + 2) for index, relevant in enumerate(relevance))
    ideal = sum(1.0 / math.log2(index + 2) for index in range(ideal_hits))
    return dcg / ideal if ideal else 0.0
