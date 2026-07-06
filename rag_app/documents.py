from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rag_app.document_parts import load_document_parts, render_document_part_text


@dataclass(frozen=True)
class Document:
    source: Path
    text: str


def load_documents(
    directory: Path | str,
    environ: dict[str, str] | None = None,
    describe_image: Callable[[Path], str] | None = None,
    extract_pdf_pages: Callable[[Path], list[tuple[int, str]]] | None = None,
) -> list[Document]:
    """Load Markdown and text documents from a directory."""
    kwargs = {}
    if extract_pdf_pages is not None:
        kwargs["extract_pdf_pages"] = extract_pdf_pages
    return [
        Document(source=part.source, text=render_document_part_text(part))
        for part in load_document_parts(directory, environ=environ, describe_image=describe_image, **kwargs)
    ]
