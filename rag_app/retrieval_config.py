from dataclasses import dataclass

from rag_app.context_packing import packing_config
from rag_app.filters import build_metadata_filter, filter_config
from rag_app.reranking import DEFAULT_RERANK_MODEL


@dataclass(frozen=True)
class RetrievalConfig:
    candidates: int
    context_limit: int
    context_max_chars: int
    enable_hybrid: bool
    enable_rerank: bool
    enable_query_rewrite: bool
    enable_graph: bool
    dedupe_similarity_threshold: float
    max_chunks_per_source: int
    rerank_model: str
    metadata_filter: dict[str, object] | None

    def to_trace_metadata(self) -> dict[str, object]:
        return {
            "candidates": self.candidates,
            "context_limit": self.context_limit,
            "context_max_chars": self.context_max_chars,
            "enable_hybrid": self.enable_hybrid,
            "enable_rerank": self.enable_rerank,
            "enable_query_rewrite": self.enable_query_rewrite,
            "enable_graph": self.enable_graph,
            "dedupe_similarity_threshold": self.dedupe_similarity_threshold,
            "max_chunks_per_source": self.max_chunks_per_source,
            "rerank_model": self.rerank_model,
            "metadata_filter": self.metadata_filter,
        }


def retrieval_config(environ: dict[str, str]) -> RetrievalConfig:
    return RetrievalConfig(
        candidates=int(environ.get("RAG_RETRIEVAL_CANDIDATES", "12")),
        context_limit=int(environ.get("RAG_CONTEXT_LIMIT", "4")),
        context_max_chars=packing_config(environ).max_chars,
        enable_hybrid=_enabled(environ.get("RAG_ENABLE_HYBRID", "")),
        enable_rerank=_enabled(environ.get("RAG_ENABLE_RERANK", "")),
        enable_query_rewrite=_enabled(environ.get("RAG_ENABLE_QUERY_REWRITE", "")),
        enable_graph=_enabled(environ.get("RAG_ENABLE_GRAPH", "")),
        dedupe_similarity_threshold=float(environ.get("RAG_DEDUPE_SIMILARITY", "0.92")),
        max_chunks_per_source=int(environ.get("RAG_MAX_CHUNKS_PER_SOURCE", "2")),
        rerank_model=environ.get("RAG_RERANK_MODEL", DEFAULT_RERANK_MODEL),
        metadata_filter=build_metadata_filter(filter_config(environ)),
    )


def _enabled(value: str) -> bool:
    return value.lower() in {"1", "true", "yes"}
