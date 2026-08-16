from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from time import perf_counter

from rag_app.eval.context_eval import evaluate_contexts
from rag_app.eval.retrieval_eval import evaluate_retrieval
from rag_app.eval.schemas import EvalCase, EvalCaseResult, EvalRunResult, RetrieveFn, utc_run_id


def run_retrieval_eval(cases: list[EvalCase], retrieve_fn: RetrieveFn, k: int) -> EvalRunResult:
    started_at = datetime.now(timezone.utc).isoformat()
    case_results: list[EvalCaseResult] = []

    for case in cases:
        started = perf_counter()
        error = None
        contexts = []
        try:
            contexts = retrieve_fn(case)
        except Exception as exc:  # pragma: no cover - defensive path for CLI runs
            error = str(exc)
        retrieval_metrics = evaluate_retrieval(case, contexts, k=k)
        context_metrics = evaluate_contexts(contexts)
        passed = error is None and retrieval_metrics.hits > 0
        case_results.append(
            EvalCaseResult(
                case=case,
                contexts=tuple(contexts),
                retrieval=retrieval_metrics,
                context=context_metrics,
                passed=passed,
                duration_ms=round((perf_counter() - started) * 1000),
                error=error,
            )
        )

    return EvalRunResult(
        run_id=utc_run_id(),
        started_at=started_at,
        k=k,
        case_results=tuple(case_results),
        summary=summarize_results(case_results),
        by_category=summarize_by_category(case_results),
    )


def summarize_results(results: list[EvalCaseResult]) -> dict[str, float | int]:
    total = len(results)
    if total == 0:
        return {
            "total": 0,
            "passed": 0,
            "passRate": 0.0,
            "retrieval.recallAtK": 0.0,
            "retrieval.precisionAtK": 0.0,
            "retrieval.mrr": 0.0,
            "retrieval.ndcgAtK": 0.0,
            "context.avgChars": 0.0,
            "context.duplicateSourceRate": 0.0,
        }

    passed = sum(1 for result in results if result.passed)
    return {
        "total": total,
        "passed": passed,
        "passRate": passed / total,
        "retrieval.recallAtK": _avg(result.retrieval.recall_at_k for result in results),
        "retrieval.precisionAtK": _avg(result.retrieval.precision_at_k for result in results),
        "retrieval.mrr": _avg(result.retrieval.mrr for result in results),
        "retrieval.ndcgAtK": _avg(result.retrieval.ndcg_at_k for result in results),
        "context.avgChars": _avg(result.context.context_chars for result in results),
        "context.duplicateSourceRate": _avg(result.context.duplicate_source_rate for result in results),
    }


def summarize_by_category(results: list[EvalCaseResult]) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[EvalCaseResult]] = defaultdict(list)
    for result in results:
        grouped[result.case.category].append(result)
    return {category: summarize_results(items) for category, items in grouped.items()}


def _avg(values) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0
