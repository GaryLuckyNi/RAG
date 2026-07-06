from dataclasses import dataclass

from rag_app.entity_extraction import extract_entities
from rag_app.graph_evidence import GraphEvidence
from rag_app.graph_store import GraphStore, graph_config


@dataclass(frozen=True)
class GraphRetrievalConfig:
    enabled: bool
    max_evidence: int


def graph_retrieval_config(environ: dict[str, str]) -> GraphRetrievalConfig:
    store_config = graph_config(environ)
    return GraphRetrievalConfig(
        enabled=store_config.enabled or _enabled(environ.get("RAG_ENABLE_GRAPH")),
        max_evidence=int(environ.get("RAG_GRAPH_MAX_EVIDENCE", "8")),
    )


def seed_entities(question: str, contexts: list[dict[str, str]]) -> list[str]:
    text_parts = [question]
    text_parts.extend(context.get("text", "") for context in contexts)
    seen = set()
    seeds = []
    for entity in extract_entities("\n".join(text_parts)):
        if entity.normalized_name in seen:
            continue
        seen.add(entity.normalized_name)
        seeds.append(entity.normalized_name)
    return seeds


def retrieve_graph_evidence(
    question: str,
    vector_contexts: list[dict[str, str]],
    graph_store: GraphStore,
    environ: dict[str, str],
) -> list[GraphEvidence]:
    config = graph_retrieval_config(environ)
    if not config.enabled:
        return []
    seeds = seed_entities(question, vector_contexts)
    if not seeds:
        return []
    rows = graph_store.query_related_evidence(seeds, limit=config.max_evidence)
    return [_graph_evidence_from_row(row) for row in rows]


def _graph_evidence_from_row(row: dict[str, object]) -> GraphEvidence:
    return GraphEvidence(
        entity=str(row.get("entity", "")),
        relation=str(row.get("relation", "")),
        related_entity=str(row.get("related_entity", "")),
        source=str(row.get("source", "")),
        text_preview=str(row.get("text_preview", "")),
    )


def _enabled(value: str | None) -> bool:
    if value is None:
        return False
    return value.lower() in {"1", "true", "yes"}
