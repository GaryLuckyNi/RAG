from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    expected_sources: tuple[str, ...]
    category: str = "general"
    difficulty: str = "normal"
    expected_answer: str | None = None
    must_contain: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()
    filters: dict[str, Any] = field(default_factory=dict)
    retrieval: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievedContext:
    source: str
    text: str
    score: float | None = None
    rank: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalMetrics:
    hits: int
    expected: int
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float


@dataclass(frozen=True)
class ContextMetrics:
    context_count: int
    context_chars: int
    duplicate_source_rate: float


@dataclass(frozen=True)
class EvalCaseResult:
    case: EvalCase
    contexts: tuple[RetrievedContext, ...]
    retrieval: RetrievalMetrics
    context: ContextMetrics
    passed: bool
    duration_ms: int
    error: str | None = None


@dataclass(frozen=True)
class EvalRunResult:
    run_id: str
    started_at: str
    k: int
    case_results: tuple[EvalCaseResult, ...]
    summary: dict[str, float | int]
    by_category: dict[str, dict[str, float | int]]


@dataclass(frozen=True)
class EvalDatasetError:
    path: str
    line: int
    message: str


@dataclass(frozen=True)
class EvalDatasetReport:
    path: str
    case_count: int
    errors: tuple[EvalDatasetError, ...] = ()
    warnings: tuple[EvalDatasetError, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


RetrieveFn = Callable[[EvalCase], list[RetrievedContext]]


def utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def to_jsonable(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    return value
