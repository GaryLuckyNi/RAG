from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable

from rag_app.query_understanding.schemas import (
    ConversationPayload,
    QueryUnderstandingConfig,
    QueryUnderstandingRequest,
    QueryUnderstandingStrategy,
    WarningMessage,
)
from rag_app.query_understanding.service import understand_query
from rag_app.query_rewriting import rewrite_queries
from rag_app.retrieval import retrieve_contexts, retrieve_contexts_with_debug


@dataclass(frozen=True)
class RetrievalOptions:
    top_k: int = 8
    context_limit: int = 4
    max_context_chars: int = 4000
    hybrid: bool = True
    rerank: bool = True
    query_rewrite: bool = True
    graph_rag: bool = False


@dataclass(frozen=True)
class ResponseMode:
    include_text: bool = True
    include_graph: bool = True
    include_scores: bool = True
    include_debug: bool = False


@dataclass(frozen=True)
class RagRetrieveRequest:
    query: str
    conversation: ConversationPayload = field(default_factory=ConversationPayload)
    query_understanding: QueryUnderstandingConfig = field(default_factory=QueryUnderstandingConfig)
    filters: dict[str, str] = field(default_factory=dict)
    retrieval: RetrievalOptions = field(default_factory=RetrievalOptions)
    response_mode: ResponseMode = field(default_factory=ResponseMode)
    request_id: str | None = None


@dataclass(frozen=True)
class SourceInfo:
    source_path: str
    source_name: str
    title: str
    chunk_index: int
    citation: str


@dataclass(frozen=True)
class ScoreInfo:
    vector: float | None = None
    lexical: float | None = None
    rerank: float | None = None
    final: float | None = None


@dataclass(frozen=True)
class EvidenceContext:
    id: str
    text: str
    source: SourceInfo
    score: ScoreInfo
    metadata: dict[str, str]


@dataclass(frozen=True)
class QueryInfo:
    original: str
    standalone: str
    rewritten: list[str]
    used_for_retrieval: list[str]


@dataclass(frozen=True)
class QueryUnderstandingInfo:
    strategy: str
    selected_message_indexes: list[int]
    dropped_message_indexes: list[int]
    reason: str


@dataclass(frozen=True)
class RetrievalMetadata:
    duration_ms: int
    context_count: int
    graph_evidence_count: int
    retrieval: dict[str, object]


@dataclass(frozen=True)
class RagRetrieveResult:
    request_id: str | None
    query: QueryInfo
    query_understanding: QueryUnderstandingInfo
    contexts: list[EvidenceContext]
    graph_evidence: list[dict[str, object]]
    sources: list[SourceInfo]
    metadata: RetrievalMetadata
    warnings: list[WarningMessage]


RetrieveContextsFn = Callable[[str, object, dict[str, str]], list[dict[str, str]]]


def retrieve_evidence(
    request: RagRetrieveRequest,
    collection: object,
    environ: dict[str, str],
    retrieve_contexts_fn: RetrieveContextsFn = retrieve_contexts,
) -> RagRetrieveResult:
    started = perf_counter()
    understanding = understand_query(
        QueryUnderstandingRequest(
            query=request.query,
            conversation=request.conversation,
            query_understanding=request.query_understanding,
        )
    )
    retrieval_environ = _environ_for_retrieval(request, environ)
    debug: dict[str, object] | None = None
    if request.response_mode.include_debug and retrieve_contexts_fn is retrieve_contexts:
        retrieval_result = retrieve_contexts_with_debug(understanding.standalone, collection, retrieval_environ)
        raw_contexts = retrieval_result.contexts
        debug = retrieval_result.debug
    else:
        raw_contexts = retrieve_contexts_fn(understanding.standalone, collection, retrieval_environ)
    warnings = list(understanding.warnings)
    graph_evidence: list[dict[str, object]] = []
    if request.retrieval.graph_rag:
        warnings.append(
            WarningMessage(
                code="graph_retrieval_not_implemented",
                message="Knowledge graph retrieval is reserved as a future retrieval type and was not executed.",
            )
        )

    contexts = [_context_from_raw(index, context, request.response_mode) for index, context in enumerate(raw_contexts, start=1)]
    sources = _unique_sources(contexts)
    rewritten = rewrite_queries(understanding.standalone) if request.retrieval.query_rewrite else [understanding.standalone]
    return RagRetrieveResult(
        request_id=request.request_id,
        query=QueryInfo(
            original=understanding.original,
            standalone=understanding.standalone,
            rewritten=rewritten,
            used_for_retrieval=rewritten,
        ),
        query_understanding=QueryUnderstandingInfo(
            strategy=request.query_understanding.strategy.value,
            selected_message_indexes=understanding.selected_message_indexes,
            dropped_message_indexes=understanding.dropped_message_indexes,
            reason=understanding.reason,
        ),
        contexts=contexts,
        graph_evidence=graph_evidence,
        sources=sources,
        metadata=RetrievalMetadata(
            duration_ms=round((perf_counter() - started) * 1000),
            context_count=len(contexts),
            graph_evidence_count=len(graph_evidence),
            retrieval={
                "hybrid": request.retrieval.hybrid,
                "rerank": request.retrieval.rerank,
                "queryRewrite": request.retrieval.query_rewrite,
                "graphRag": request.retrieval.graph_rag,
                "retrievalTypes": _retrieval_types(request.retrieval),
                **({"debug": debug} if request.response_mode.include_debug and debug is not None else {}),
            },
        ),
        warnings=warnings,
    )


def _environ_for_retrieval(request: RagRetrieveRequest, environ: dict[str, str]) -> dict[str, str]:
    merged = dict(environ)
    visibility = request.filters.get("visibility")
    doc_type = request.filters.get("docType")
    part_type = request.filters.get("partType")
    source_type = request.filters.get("sourceType")
    authority_level = request.filters.get("authorityLevel")
    expired = request.filters.get("expired")
    effective_date_from = request.filters.get("effectiveDateFrom")
    effective_date_to = request.filters.get("effectiveDateTo")
    merged.update(
        {
            "RAG_RETRIEVAL_CANDIDATES": str(request.retrieval.top_k),
            "RAG_CONTEXT_LIMIT": str(request.retrieval.context_limit),
            "RAG_CONTEXT_MAX_CHARS": str(request.retrieval.max_context_chars),
            "RAG_ENABLE_HYBRID": str(request.retrieval.hybrid).lower(),
            "RAG_ENABLE_RERANK": str(request.retrieval.rerank).lower(),
            "RAG_ENABLE_QUERY_REWRITE": str(request.retrieval.query_rewrite).lower(),
            "RAG_ENABLE_GRAPH": "false",
        }
    )
    if visibility is not None:
        merged["RAG_VISIBILITY"] = visibility
    if doc_type is not None:
        merged["RAG_DOC_TYPE"] = doc_type
    if part_type is not None:
        merged["RAG_PART_TYPE"] = part_type
    if source_type is not None:
        merged["RAG_SOURCE_TYPE"] = source_type
    if authority_level is not None:
        merged["RAG_AUTHORITY_LEVEL"] = authority_level
    if expired is not None:
        merged["RAG_EXPIRED"] = expired
    if effective_date_from is not None:
        merged["RAG_EFFECTIVE_DATE_FROM"] = effective_date_from
    if effective_date_to is not None:
        merged["RAG_EFFECTIVE_DATE_TO"] = effective_date_to
    return merged


def _context_from_raw(index: int, context: dict[str, str], response_mode: ResponseMode) -> EvidenceContext:
    source_path = context.get("source_path", "")
    citation = context.get("source", source_path or f"source {index}")
    title = context.get("title") or _title_from_citation(citation)
    chunk_index = int(context.get("chunk_index") or index)
    source_name = source_path.rsplit("/", 1)[-1] if source_path else citation.split(" · ")[0]
    score = float(context.get("score") or 0)
    return EvidenceContext(
        id=f"{source_path or citation}#{chunk_index}",
        text=context.get("text", "") if response_mode.include_text else "",
        source=SourceInfo(
            source_path=source_path,
            source_name=source_name,
            title=title,
            chunk_index=chunk_index,
            citation=citation,
        ),
        score=ScoreInfo(final=score if response_mode.include_scores else None),
        metadata={
            "visibility": str(context.get("visibility", "")),
            "docType": str(context.get("doc_type", "")),
            "partType": str(context.get("part_type", "")),
            "sourceType": str(context.get("source_type", "")),
            "authorityLevel": str(context.get("authority_level", "")),
            "expired": str(context.get("expired", "")),
            "effectiveDate": str(context.get("effective_date", "")),
        },
    )


def _unique_sources(contexts: list[EvidenceContext]) -> list[SourceInfo]:
    sources = []
    seen = set()
    for context in contexts:
        key = context.source.citation
        if key in seen:
            continue
        seen.add(key)
        sources.append(context.source)
    return sources


def _retrieval_types(options: RetrievalOptions) -> list[str]:
    types = ["vector"]
    if options.hybrid:
        types.append("hybrid")
    if options.rerank:
        types.append("rerank")
    if options.graph_rag:
        types.append("graph")
    return types


def _title_from_citation(citation: str) -> str:
    parts = [part.strip() for part in citation.split("·")]
    return parts[1] if len(parts) > 1 else parts[0]
