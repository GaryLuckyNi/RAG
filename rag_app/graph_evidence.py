from dataclasses import dataclass


@dataclass(frozen=True)
class GraphEvidence:
    entity: str
    relation: str
    related_entity: str
    source: str
    text_preview: str


def format_graph_evidence(evidence: list[GraphEvidence]) -> str:
    if not evidence:
        return "No graph evidence was retrieved."

    blocks = []
    for index, item in enumerate(evidence, start=1):
        blocks.append(
            f"[G{index}] Entity: {item.entity}\n"
            f"Relation: {item.relation} -> {item.related_entity}\n"
            f"Source: {item.source}\n"
            f"Evidence: {item.text_preview}"
        )
    return "\n\n".join(blocks)


def graph_sources(evidence: list[GraphEvidence]) -> list[str]:
    sources = []
    seen = set()
    for item in evidence:
        if item.source in seen:
            continue
        seen.add(item.source)
        sources.append(item.source)
    return sources
