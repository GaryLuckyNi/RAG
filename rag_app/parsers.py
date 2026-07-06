import re
from html.parser import HTMLParser


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in {"script", "style"}:
            self._skip_depth += 1
        if tag in {"p", "div", "section", "article", "br", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip_depth:
            self._skip_depth -= 1
        if tag in {"p", "div", "section", "article", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        return _normalize_whitespace("".join(self.parts))


def supported_suffixes() -> set[str]:
    return {".md", ".txt", ".html", ".htm"}


def parse_document_text(suffix: str, raw_text: str) -> str:
    normalized_suffix = suffix.lower()
    if normalized_suffix in {".md", ".txt"}:
        return raw_text.strip()
    if normalized_suffix in {".html", ".htm"}:
        parser = _HTMLTextExtractor()
        parser.feed(raw_text)
        return parser.text()
    raise ValueError(f"Unsupported document type: {suffix}")


def _normalize_whitespace(text: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()
