from __future__ import annotations

from rag_app.eval.schemas import ContextMetrics, RetrievedContext


def evaluate_contexts(contexts: list[RetrievedContext]) -> ContextMetrics:
    sources = [_document_source(context.source) for context in contexts]
    duplicate_count = len(sources) - len(set(sources))
    return ContextMetrics(
        context_count=len(contexts),
        context_chars=sum(len(context.text) for context in contexts),
        duplicate_source_rate=duplicate_count / len(contexts) if contexts else 0.0,
    )


def _document_source(source: str) -> str:
    return source.split(" · ", 1)[0]
