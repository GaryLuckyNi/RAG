from dataclasses import dataclass
from html.parser import HTMLParser
import os
from pathlib import Path
import re
from typing import Callable

from rag_app.parsers import parse_document_text, supported_suffixes
from rag_app.pdf import extract_pdf_pages as default_extract_pdf_pages, pdf_suffixes
from rag_app.video import load_transcript_segments, transcript_sidecar_paths, video_suffixes
from rag_app.vision import describe_image_from_env


@dataclass(frozen=True)
class DocumentPart:
    source: Path
    kind: str
    text: str
    metadata: dict[str, str]


def load_document_parts(
    directory: Path | str,
    environ: dict[str, str] | None = None,
    describe_image: Callable[[Path], str] | None = None,
    extract_pdf_pages: Callable[[Path], list[tuple[int, str]]] = default_extract_pdf_pages,
) -> list[DocumentPart]:
    from rag_app.multimodal import load_image_part, media_suffixes, sidecar_candidates

    root = Path(directory)
    if not root.exists() or not root.is_dir():
        return []

    environ = os.environ if environ is None else environ
    describe_image = describe_image or (lambda path: describe_image_from_env(path, environ))
    media_paths = [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in media_suffixes()
    ]
    media_sidecars = {
        sidecar
        for media_path in media_paths
        for sidecar in sidecar_candidates(media_path)
        if sidecar.exists()
    }
    embedded_image_paths = _embedded_image_paths(root)
    video_transcript_sidecars = transcript_sidecar_paths(root)

    parts = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in media_suffixes():
            if path in embedded_image_paths:
                continue
            image_part = load_image_part(path, describe_image=describe_image)
            if image_part is not None:
                parts.append(image_part)
            continue
        if path.suffix.lower() in pdf_suffixes():
            parts.extend(load_pdf_parts(path, extract_pdf_pages=extract_pdf_pages))
            continue
        if path.suffix.lower() in video_suffixes():
            parts.extend(load_video_transcript_parts(path))
            continue
        if path in media_sidecars or path in video_transcript_sidecars or path.suffix.lower() not in supported_suffixes():
            continue
        structured_parts = load_structured_text_parts(path)
        if structured_parts:
            parts.extend(structured_parts)
            parts.extend(load_embedded_image_parts(path, root, describe_image=describe_image))
    return parts


def load_video_transcript_parts(path: Path) -> list[DocumentPart]:
    transcript = load_transcript_segments(path)
    if transcript is None:
        return []
    transcript_path, segments = transcript
    parts = []
    for segment_index, segment in enumerate(segments, start=1):
        parts.append(
            DocumentPart(
                source=path,
                kind="video_transcript",
                text=segment.text,
                metadata={
                    "source_type": "video",
                    "segment_index": str(segment_index),
                    "start_time": segment.start_time,
                    "transcript_path": transcript_path.as_posix(),
                },
            )
        )
    return parts


def load_pdf_parts(
    path: Path,
    extract_pdf_pages: Callable[[Path], list[tuple[int, str]]] = default_extract_pdf_pages,
) -> list[DocumentPart]:
    parts = []
    for page_number, text in extract_pdf_pages(path):
        stripped = text.strip()
        if not stripped:
            continue
        page_text, table_blocks, code_blocks = _extract_markdown_blocks(stripped)
        parts.append(
            DocumentPart(
                source=path,
                kind="pdf_page",
                text=page_text or stripped,
                metadata={
                    "source_type": "pdf",
                    "page_number": str(page_number),
                },
            )
        )
        for index, table in enumerate(table_blocks, start=1):
            parts.append(
                DocumentPart(
                    source=path,
                    kind="table",
                    text=table,
                    metadata={
                        "source_type": "pdf",
                        "page_number": str(page_number),
                        "table_index": str(index),
                    },
                )
            )
        for index, code in enumerate(code_blocks, start=1):
            parts.append(
                DocumentPart(
                    source=path,
                    kind="code",
                    text=code["text"],
                    metadata={
                        "source_type": "pdf",
                        "page_number": str(page_number),
                        "code_index": str(index),
                        "language": code["language"],
                    },
                )
            )
    return parts


def load_embedded_image_parts(
    document_path: Path,
    root: Path,
    describe_image: Callable[[Path], str] | None = None,
) -> list[DocumentPart]:
    parts = []
    for reference in _image_references(document_path):
        image_path = _resolve_media_path(document_path.parent, reference["target"], root)
        if image_path is None:
            continue
        part = _embedded_image_part(
            image_path=image_path,
            document_path=document_path,
            alt_text=reference["alt_text"],
            surrounding_text=reference["surrounding_text"],
            describe_image=describe_image,
        )
        if part is not None:
            parts.append(part)
    return parts


def load_structured_text_parts(path: Path) -> list[DocumentPart]:
    raw_text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".md":
        return _markdown_document_parts(path, raw_text)
    if suffix in {".html", ".htm"}:
        return _html_document_parts(path, raw_text)
    text_part = load_text_part(path, raw_text=raw_text)
    return [text_part] if text_part is not None else []


def load_text_part(path: Path, raw_text: str | None = None) -> DocumentPart | None:
    raw_text = path.read_text(encoding="utf-8") if raw_text is None else raw_text
    text = parse_document_text(path.suffix, raw_text)
    if not text:
        return None
    return DocumentPart(
        source=path,
        kind="text",
        text=text,
        metadata={"source_type": _source_type(path)},
    )


def render_document_part_text(part: DocumentPart) -> str:
    if part.kind == "image":
        from rag_app.multimodal import render_image_part_text

        return render_image_part_text(part)
    if part.kind == "pdf_page":
        return (
            f"PDF file: {part.source.as_posix()}\n"
            f"Page: {part.metadata.get('page_number', 'unknown')}\n\n"
            f"{part.text}"
        )
    if part.kind == "video_transcript":
        time = part.metadata.get("start_time", "")
        time_line = f"Time: {time}\n" if time else ""
        return (
            f"Video file: {part.source.as_posix()}\n"
            f"{time_line}"
            f"Transcript: {part.metadata.get('transcript_path', 'unknown transcript')}\n\n"
            f"{part.text}"
        )
    if part.kind == "table":
        return (
            f"Table file: {part.source.as_posix()}\n"
            f"Table index: {part.metadata.get('table_index', 'unknown')}\n\n"
            f"{part.text}"
        )
    if part.kind == "code":
        language = part.metadata.get("language", "")
        language_line = f"Code language: {language}\n" if language else ""
        return (
            f"Code file: {part.source.as_posix()}\n"
            f"Code index: {part.metadata.get('code_index', 'unknown')}\n"
            f"{language_line}\n"
            f"{part.text}"
        )
    return part.text


def _markdown_document_parts(path: Path, raw_text: str) -> list[DocumentPart]:
    cleaned_text, table_blocks, code_blocks = _extract_markdown_blocks(raw_text)
    parts = []
    text_part = load_text_part(path, raw_text=cleaned_text)
    if text_part is not None:
        parts.append(text_part)
    for index, table in enumerate(table_blocks, start=1):
        parts.append(
            DocumentPart(
                source=path,
                kind="table",
                text=table,
                metadata={"source_type": "markdown", "table_index": str(index)},
            )
        )
    for index, code in enumerate(code_blocks, start=1):
        parts.append(
            DocumentPart(
                source=path,
                kind="code",
                text=code["text"],
                metadata={
                    "source_type": "markdown",
                    "code_index": str(index),
                    "language": code["language"],
                },
            )
        )
    return parts


def _extract_markdown_blocks(raw_text: str) -> tuple[str, list[str], list[dict[str, str]]]:
    lines = raw_text.splitlines()
    text_lines = []
    table_blocks = []
    code_blocks = []
    index = 0
    while index < len(lines):
        line = lines[index]
        code_match = re.match(r"^\s*```\s*([A-Za-z0-9_+.-]*)\s*$", line)
        if code_match:
            language = code_match.group(1).strip()
            code_lines = []
            index += 1
            while index < len(lines) and not re.match(r"^\s*```\s*$", lines[index]):
                code_lines.append(lines[index])
                index += 1
            if index < len(lines):
                index += 1
            code_text = "\n".join(code_lines).strip()
            if code_text:
                code_blocks.append({"language": language, "text": code_text})
            text_lines.append("")
            continue

        if _is_markdown_table_start(lines, index):
            table_lines = [lines[index], lines[index + 1]]
            index += 2
            while index < len(lines) and "|" in lines[index].strip():
                table_lines.append(lines[index])
                index += 1
            table = "\n".join(line.rstrip() for line in table_lines).strip()
            if table:
                table_blocks.append(table)
            text_lines.append("")
            continue

        text_lines.append(line)
        index += 1
    return _normalize_markdown_text("\n".join(text_lines)), table_blocks, code_blocks


def _is_markdown_table_start(lines: list[str], index: int) -> bool:
    if index + 1 >= len(lines):
        return False
    header = lines[index].strip()
    separator = lines[index + 1].strip()
    if "|" not in header or "|" not in separator:
        return False
    return bool(re.match(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$", separator))


def _normalize_markdown_text(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _html_document_parts(path: Path, raw_text: str) -> list[DocumentPart]:
    extractor = _HTMLStructuredExtractor()
    extractor.feed(raw_text)
    parts = []
    text = extractor.text()
    if text:
        parts.append(
            DocumentPart(
                source=path,
                kind="text",
                text=text,
                metadata={"source_type": "html"},
            )
        )
    for index, table in enumerate(extractor.tables, start=1):
        parts.append(
            DocumentPart(
                source=path,
                kind="table",
                text=table,
                metadata={"source_type": "html", "table_index": str(index)},
            )
        )
    for index, code in enumerate(extractor.codes, start=1):
        parts.append(
            DocumentPart(
                source=path,
                kind="code",
                text=code["text"],
                metadata={
                    "source_type": "html",
                    "code_index": str(index),
                    "language": code["language"],
                },
            )
        )
    return parts


class _HTMLStructuredExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.text_parts: list[str] = []
        self.tables: list[str] = []
        self.codes: list[dict[str, str]] = []
        self._skip_depth = 0
        self._table_depth = 0
        self._current_table: list[list[str]] = []
        self._current_row: list[str] = []
        self._current_cell: list[str] = []
        self._in_cell = False
        self._code_depth = 0
        self._current_code: list[str] = []
        self._current_language = ""

    def handle_starttag(self, tag: str, attrs) -> None:
        attributes = dict(attrs)
        if tag in {"script", "style"}:
            self._skip_depth += 1
            return
        if tag == "table":
            self._table_depth += 1
            if self._table_depth == 1:
                self._current_table = []
            return
        if self._table_depth:
            if tag == "tr":
                self._current_row = []
            elif tag in {"th", "td"}:
                self._in_cell = True
                self._current_cell = []
            return
        if tag in {"pre", "code"}:
            if self._code_depth == 0:
                self._current_code = []
                self._current_language = _html_code_language(attributes)
            elif not self._current_language:
                self._current_language = _html_code_language(attributes)
            self._code_depth += 1
            return
        if tag in {"p", "div", "section", "article", "br", "li", "h1", "h2", "h3"}:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._table_depth:
            if tag in {"th", "td"} and self._in_cell:
                cell = " ".join("".join(self._current_cell).split())
                self._current_row.append(cell)
                self._current_cell = []
                self._in_cell = False
            elif tag == "tr" and self._current_row:
                self._current_table.append(self._current_row)
                self._current_row = []
            elif tag == "table":
                self._table_depth -= 1
                if self._table_depth == 0 and self._current_table:
                    self.tables.append(_render_html_table(self._current_table))
                    self._current_table = []
            return
        if tag in {"pre", "code"} and self._code_depth:
            self._code_depth -= 1
            if self._code_depth == 0:
                code_text = "".join(self._current_code).strip()
                if code_text:
                    self.codes.append({"language": self._current_language, "text": code_text})
                self._current_code = []
                self._current_language = ""
            return
        if tag in {"p", "div", "section", "article", "li", "h1", "h2", "h3"}:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._table_depth and self._in_cell:
            self._current_cell.append(data)
            return
        if self._code_depth:
            self._current_code.append(data)
            return
        if not self._table_depth:
            self.text_parts.append(data)

    def text(self) -> str:
        return _normalize_html_text("".join(self.text_parts))


def _html_code_language(attributes: dict[str, str]) -> str:
    class_name = attributes.get("class", "")
    match = re.search(r"(?:language|lang)-([A-Za-z0-9_+.-]+)", class_name)
    return match.group(1) if match else ""


def _render_html_table(rows: list[list[str]]) -> str:
    return "\n".join(" | ".join(cell for cell in row if cell) for row in rows if any(row)).strip()


def _normalize_html_text(text: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _source_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".md":
        return "markdown"
    if suffix in {".html", ".htm"}:
        return "html"
    return "text"


def _embedded_image_paths(root: Path) -> set[Path]:
    paths = set()
    for document_path in sorted(root.rglob("*")):
        if not document_path.is_file() or document_path.suffix.lower() not in supported_suffixes():
            continue
        for reference in _image_references(document_path):
            image_path = _resolve_media_path(document_path.parent, reference["target"], root)
            if image_path is not None:
                paths.add(image_path)
    return paths


def _image_references(path: Path) -> list[dict[str, str]]:
    raw_text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".md":
        return _markdown_image_references(raw_text)
    if suffix in {".html", ".htm"}:
        return _html_image_references(raw_text)
    return []


def _markdown_image_references(text: str) -> list[dict[str, str]]:
    references = []
    for match in re.finditer(r"!\[([^\]]*)\]\(([^)]+)\)", text):
        target = match.group(2).strip().split()[0]
        references.append(
            {
                "target": target,
                "alt_text": match.group(1).strip(),
                "surrounding_text": _surrounding_text(text, match.start(), match.end()),
            }
        )
    return references


class _HTMLImageExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.images: list[dict[str, str]] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        attributes = dict(attrs)
        if tag == "img" and attributes.get("src"):
            self.images.append(
                {
                    "target": attributes["src"],
                    "alt_text": attributes.get("alt", ""),
                    "surrounding_text": " ".join(self.text_parts[-3:]).strip(),
                }
            )

    def handle_data(self, data: str) -> None:
        stripped = data.strip()
        if stripped:
            self.text_parts.append(stripped)


def _html_image_references(text: str) -> list[dict[str, str]]:
    parser = _HTMLImageExtractor()
    parser.feed(text)
    return parser.images


def _resolve_media_path(base: Path, target: str, root: Path) -> Path | None:
    if re.match(r"^[a-z]+://", target) or target.startswith("data:"):
        return None
    path = (base / target.split("#", 1)[0].split("?", 1)[0]).resolve()
    root_resolved = root.resolve()
    if root_resolved != path and root_resolved not in path.parents:
        return None
    if not path.exists() or path.suffix.lower() not in _media_suffixes():
        return None
    return path


def _embedded_image_part(
    image_path: Path,
    document_path: Path,
    alt_text: str,
    surrounding_text: str,
    describe_image: Callable[[Path], str] | None,
) -> DocumentPart | None:
    from rag_app.multimodal import load_image_part

    image_part = load_image_part(image_path, describe_image=describe_image)
    description = image_part.text if image_part is not None else ""
    text = _embedded_image_text(alt_text, surrounding_text, description)
    if not text:
        return None
    metadata = {
        "media_type": "image",
        "embedded_in": document_path.as_posix(),
        "alt_text": alt_text,
    }
    if image_part is not None:
        metadata.update(image_part.metadata)
    return DocumentPart(source=image_path, kind="image", text=text, metadata=metadata)


def _embedded_image_text(alt_text: str, surrounding_text: str, description: str) -> str:
    blocks = []
    if alt_text:
        blocks.append(f"Image alt text: {alt_text}")
    if surrounding_text:
        blocks.append(f"Surrounding text: {surrounding_text}")
    if description:
        blocks.append(f"Image description: {description}")
    return "\n".join(blocks).strip()


def _surrounding_text(text: str, start: int, end: int) -> str:
    before = text[:start].splitlines()
    after = text[end:].splitlines()
    snippets = [line.strip() for line in before[-2:] + after[:2] if line.strip()]
    return " ".join(snippets)


def _media_suffixes() -> set[str]:
    from rag_app.multimodal import media_suffixes

    return media_suffixes()
