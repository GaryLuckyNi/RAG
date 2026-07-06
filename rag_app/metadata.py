from pathlib import Path

from rag_app.document_parts import DocumentPart


def title_from_markdown(text: str, source: Path | None = None) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped.removeprefix("# ").strip()
    if source is not None:
        return source.stem
    return "Untitled"


def build_chunk_metadata(source: Path, text: str, chunk_index: int) -> dict[str, str | int]:
    title = title_from_markdown(text, source)
    return {
        "source_path": source.as_posix(),
        "source_name": source.name,
        "title": title,
        "chunk_index": chunk_index,
        "citation": f"{source.name} · {title} · chunk {chunk_index}",
        "visibility": "public",
        "doc_type": "knowledge",
    }


def build_part_chunk_metadata(part: DocumentPart, chunk_index: int) -> dict[str, str | int]:
    metadata = build_chunk_metadata(part.source, part.text, chunk_index)
    metadata["part_type"] = part.kind
    for key, value in part.metadata.items():
        metadata[key] = value

    if part.kind == "pdf_page":
        page_number = str(part.metadata.get("page_number", ""))
        if page_number:
            metadata["title"] = f"page {page_number}"
            metadata["citation"] = f"{part.source.name} · page {page_number} · chunk {chunk_index}"
    elif part.kind == "video_transcript":
        start_time = str(part.metadata.get("start_time", ""))
        if start_time:
            metadata["title"] = start_time
            metadata["citation"] = f"{part.source.name} · {start_time} · chunk {chunk_index}"
    elif part.kind == "image":
        alt_text = str(part.metadata.get("alt_text", "")).strip()
        if alt_text:
            metadata["title"] = alt_text
            metadata["citation"] = f"{part.source.name} · {alt_text} · chunk {chunk_index}"
    elif part.kind == "table":
        table_index = str(part.metadata.get("table_index", "")).strip()
        if table_index:
            metadata["title"] = f"table {table_index}"
            metadata["citation"] = f"{part.source.name} · table {table_index} · chunk {chunk_index}"
    elif part.kind == "code":
        code_index = str(part.metadata.get("code_index", "")).strip()
        if code_index:
            metadata["title"] = f"code {code_index}"
            metadata["citation"] = f"{part.source.name} · code {code_index} · chunk {chunk_index}"
    return metadata


def readable_source(metadata: dict[str, object]) -> str:
    citation = metadata.get("citation")
    if citation:
        return str(citation)
    source = metadata.get("source") or metadata.get("source_path") or "unknown source"
    return str(source)
