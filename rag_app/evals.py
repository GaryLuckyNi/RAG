import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvaluationCase:
    question: str
    expected_sources: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalResult:
    source: str
    text: str


def load_eval_cases(path: Path | str) -> list[EvaluationCase]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        cases.append(
            EvaluationCase(
                question=data["question"],
                expected_sources=tuple(data["expected_sources"]),
            )
        )
    return cases


def source_hit(expected_sources: tuple[str, ...] | list[str], results: list[RetrievalResult]) -> bool:
    return any(expected in result.source for expected in expected_sources for result in results)


def recall_at_k(expected_sources: tuple[str, ...] | list[str], results: list[RetrievalResult], k: int) -> bool:
    return source_hit(expected_sources, results[:k])


def reciprocal_rank(expected_sources: tuple[str, ...] | list[str], results: list[RetrievalResult]) -> float:
    for index, result in enumerate(results, start=1):
        if any(expected in result.source for expected in expected_sources):
            return 1.0 / index
    return 0.0


def evaluate_retrieval_results(
    cases: list[EvaluationCase],
    results_by_question: dict[str, list[RetrievalResult]],
    k: int,
) -> dict[str, float | int]:
    total = len(cases)
    if total == 0:
        return {"total": 0, "hits": 0, "recallAtK": 0.0, "sourceHitRate": 0.0, "mrr": 0.0}

    hits = 0
    recall_hits = 0
    reciprocal_rank_sum = 0.0
    for case in cases:
        results = results_by_question.get(case.question, [])
        if source_hit(case.expected_sources, results):
            hits += 1
        if recall_at_k(case.expected_sources, results, k):
            recall_hits += 1
        reciprocal_rank_sum += reciprocal_rank(case.expected_sources, results)

    return {
        "total": total,
        "hits": hits,
        "recallAtK": recall_hits / total,
        "sourceHitRate": hits / total,
        "mrr": reciprocal_rank_sum / total,
    }
