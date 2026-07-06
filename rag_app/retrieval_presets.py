from dataclasses import replace
from enum import Enum

from rag_app.rag_service import RetrievalOptions


class RetrievalPreset(str, Enum):
    SIMPLE = "simple"
    NORMAL = "normal"
    DEEP = "deep"
    COMPARE = "compare"
    SUMMARY = "summary"
    TROUBLESHOOTING = "troubleshooting"


PRESETS: dict[RetrievalPreset, RetrievalOptions] = {
    RetrievalPreset.SIMPLE: RetrievalOptions(top_k=5, context_limit=2, max_context_chars=1500, hybrid=True, rerank=True, query_rewrite=False),
    RetrievalPreset.NORMAL: RetrievalOptions(),
    RetrievalPreset.DEEP: RetrievalOptions(top_k=24, context_limit=6, max_context_chars=8000, hybrid=True, rerank=True, query_rewrite=True),
    RetrievalPreset.COMPARE: RetrievalOptions(top_k=20, context_limit=6, max_context_chars=7000, hybrid=True, rerank=True, query_rewrite=True),
    RetrievalPreset.SUMMARY: RetrievalOptions(top_k=24, context_limit=8, max_context_chars=10000, hybrid=True, rerank=True, query_rewrite=True),
    RetrievalPreset.TROUBLESHOOTING: RetrievalOptions(top_k=16, context_limit=5, max_context_chars=6000, hybrid=True, rerank=True, query_rewrite=True),
}


def retrieval_options_for_preset(preset: RetrievalPreset | None) -> RetrievalOptions:
    if preset is None:
        return RetrievalOptions()
    return PRESETS[preset]


def merge_retrieval_options(base: RetrievalOptions, overrides: dict[str, object]) -> RetrievalOptions:
    mapping = {
        "topK": "top_k",
        "contextLimit": "context_limit",
        "maxContextChars": "max_context_chars",
        "hybrid": "hybrid",
        "rerank": "rerank",
        "queryRewrite": "query_rewrite",
        "graphRag": "graph_rag",
    }
    values = {
        target: overrides[source]
        for source, target in mapping.items()
        if source in overrides and overrides[source] is not None
    }
    return replace(base, **values)
