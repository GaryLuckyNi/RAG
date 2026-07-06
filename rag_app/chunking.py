import re


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into fixed-size overlapping chunks as a fallback strategy."""
    return fixed_size_chunk_text(text, chunk_size=chunk_size, overlap=overlap)


def recursive_chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap_ratio: float = 0.15,
    overlap_chars: int | None = None,
) -> list[str]:
    """Split text by paragraph, sentence, then character fallback."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap_ratio < 0:
        raise ValueError("overlap_ratio must be non-negative")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    overlap = _overlap_chars(chunk_size, overlap_ratio, overlap_chars)
    base_chunks = _recursive_split(cleaned, chunk_size)
    return _add_overlap(base_chunks, overlap)


def fixed_size_chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(cleaned), step):
        chunk = cleaned[start : start + chunk_size]
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def markdown_chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split Markdown by heading sections before recursive splitting."""
    sections = _markdown_sections(text)
    chunks = []
    for section in sections:
        if len(section) <= chunk_size:
            chunks.append(section)
        else:
            chunks.extend(recursive_chunk_text(section, chunk_size=chunk_size, overlap_chars=overlap))
    return chunks


def chunk_document_part_text(
    text: str,
    source_type: str,
    part_type: str = "text",
    chunk_size: int = 800,
    overlap_ratio: float = 0.15,
    overlap_chars: int | None = None,
) -> list[str]:
    if part_type in {"table", "code"}:
        return _special_block_chunks(text)
    if source_type == "markdown":
        overlap = _overlap_chars(chunk_size, overlap_ratio, overlap_chars)
        return markdown_chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    return recursive_chunk_text(
        text,
        chunk_size=chunk_size,
        overlap_ratio=overlap_ratio,
        overlap_chars=overlap_chars,
    )


def _markdown_sections(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []

    sections = []
    current = []
    for line in cleaned.splitlines():
        if re.match(r"^#{1,6}\s+", line) and current:
            sections.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip())
    return [section for section in sections if section]


def _recursive_split(text: str, chunk_size: int) -> list[str]:
    paragraphs = _split_paragraphs(text)
    if len(paragraphs) > 1:
        return _pack_units(paragraphs, chunk_size)

    sentences = _split_sentences(text)
    if len(sentences) > 1:
        return _pack_units(sentences, chunk_size)

    return fixed_size_chunk_text(text, chunk_size=chunk_size, overlap=0)


def _pack_units(units: list[str], chunk_size: int) -> list[str]:
    chunks = []
    current = ""
    for unit in units:
        if len(unit) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(_recursive_split(unit, chunk_size))
            continue

        separator = "\n\n" if current and _looks_like_paragraph(unit) else " "
        candidate = f"{current}{separator}{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            current = unit
    if current:
        chunks.append(current.strip())
    return [chunk for chunk in chunks if chunk]


def _split_paragraphs(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n\s*\n", text.strip()) if part.strip()]


def _split_sentences(text: str) -> list[str]:
    pattern = r"[^。！？.!?]+[。！？.!?]?"
    return [match.group(0).strip() for match in re.finditer(pattern, text.strip()) if match.group(0).strip()]


def _add_overlap(chunks: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(chunks) <= 1:
        return chunks
    overlapped = [chunks[0]]
    for index in range(1, len(chunks)):
        prefix = _overlap_prefix(chunks[index - 1], overlap)
        chunk = chunks[index]
        if prefix and not chunk.startswith(prefix):
            chunk = f"{prefix}\n\n{chunk}"
        overlapped.append(chunk)
    return overlapped


def _overlap_prefix(text: str, overlap: int) -> str:
    return text[-overlap:].strip()


def _overlap_chars(chunk_size: int, overlap_ratio: float, overlap_chars: int | None) -> int:
    overlap = int(chunk_size * overlap_ratio) if overlap_chars is None else overlap_chars
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    return overlap


def _looks_like_paragraph(unit: str) -> bool:
    return "\n" in unit or len(unit) > 40


def _special_block_chunks(text: str) -> list[str]:
    cleaned = text.strip()
    return [cleaned] if cleaned else []
