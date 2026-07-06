from dataclasses import dataclass, field

from rag_app.query_understanding.schemas import WarningMessage


@dataclass(frozen=True)
class RetrievalQuery:
    text: str
    rewritten: list[str]
    metadata_filter: dict[str, object] | None
    candidates: int
    context_limit: int


@dataclass(frozen=True)
class RetrievalHit:
    id: str
    text: str
    source: str
    metadata: dict[str, object]
    score: float = 0.0
    retriever: str = "unknown"

    def to_context(self) -> dict[str, object]:
        context = dict(self.metadata)
        context.update(
            {
                "id": self.id,
                "text": self.text,
                "source": self.source,
                "score": self.score,
                "retriever": self.retriever,
            }
        )
        return context


@dataclass(frozen=True)
class RetrievalResult:
    hits: list[RetrievalHit] = field(default_factory=list)
    warnings: list[WarningMessage] = field(default_factory=list)
