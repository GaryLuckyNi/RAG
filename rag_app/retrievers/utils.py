def context_id(context: dict[str, object]) -> str:
    source_path = str(context.get("source_path") or "")
    chunk_index = str(context.get("chunk_index") or "")
    source = str(context.get("source") or "")
    if source_path and chunk_index:
        return f"{source_path}#{chunk_index}"
    return source or str(context.get("id") or "")


def context_source(context: dict[str, object]) -> str:
    return str(context.get("source") or context.get("citation") or context_id(context))
