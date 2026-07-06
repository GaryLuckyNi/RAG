from dataclasses import dataclass


@dataclass(frozen=True)
class FilterConfig:
    visibility: str | None
    doc_type: str | None
    part_type: str | None = None
    source_type: str | None = None
    authority_level: str | None = None
    expired: str | None = None
    effective_date_from: str | None = None
    effective_date_to: str | None = None


def filter_config(environ: dict[str, str]) -> FilterConfig:
    return FilterConfig(
        visibility=environ.get("RAG_VISIBILITY", "public") or None,
        doc_type=environ.get("RAG_DOC_TYPE") or None,
        part_type=environ.get("RAG_PART_TYPE") or None,
        source_type=environ.get("RAG_SOURCE_TYPE") or None,
        authority_level=environ.get("RAG_AUTHORITY_LEVEL") or None,
        expired=environ.get("RAG_EXPIRED") or None,
        effective_date_from=environ.get("RAG_EFFECTIVE_DATE_FROM") or None,
        effective_date_to=environ.get("RAG_EFFECTIVE_DATE_TO") or None,
    )


def build_metadata_filter(config: FilterConfig) -> dict[str, object] | None:
    clauses = []
    if config.visibility:
        clauses.append({"visibility": config.visibility})
    if config.doc_type:
        clauses.append({"doc_type": config.doc_type})
    if config.part_type:
        clauses.append({"part_type": config.part_type})
    if config.source_type:
        clauses.append({"source_type": config.source_type})
    if config.authority_level:
        clauses.append({"authority_level": config.authority_level})
    if config.expired:
        clauses.append({"expired": config.expired})
    if config.effective_date_from:
        clauses.append({"effective_date": {"$gte": config.effective_date_from}})
    if config.effective_date_to:
        clauses.append({"effective_date": {"$lte": config.effective_date_to}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}
