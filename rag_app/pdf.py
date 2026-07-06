from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PdfPage:
    page_number: int
    text: str


def pdf_suffixes() -> set[str]:
    return {".pdf"}


def extract_pdf_pages(path: Path) -> list[tuple[int, str]]:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError:
        return []

    reader = PdfReader(str(path))
    pages = []
    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        pages.append((index, text))
    return pages
