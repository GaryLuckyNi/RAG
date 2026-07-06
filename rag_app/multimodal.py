from pathlib import Path
from typing import Callable

from rag_app.document_parts import DocumentPart


def media_suffixes() -> set[str]:
    return {".png", ".jpg", ".jpeg", ".webp"}


def sidecar_candidates(path: Path) -> list[Path]:
    return [
        path.with_name(f"{path.name}.txt"),
        path.with_name(f"{path.name}.md"),
        path.with_suffix(".txt"),
        path.with_suffix(".md"),
    ]


def load_image_part(path: Path, describe_image: Callable[[Path], str] | None = None) -> DocumentPart | None:
    if path.suffix.lower() not in media_suffixes():
        return None

    for sidecar_path in sidecar_candidates(path):
        if not sidecar_path.exists() or not sidecar_path.is_file():
            continue
        text = sidecar_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        return DocumentPart(
            source=path,
            kind="image",
            text=text,
            metadata={
                "media_type": "image",
                "sidecar_path": sidecar_path.as_posix(),
            },
        )
    if describe_image is None:
        return None

    text = describe_image(path).strip()
    if not text:
        return None
    return DocumentPart(
        source=path,
        kind="image",
        text=text,
        metadata={
            "media_type": "image",
            "description_provider": "deepseek-compatible-vision",
        },
    )


def render_image_part_text(part: DocumentPart) -> str:
    if "sidecar_path" in part.metadata:
        description_line = f"Sidecar description: {part.metadata['sidecar_path']}"
    else:
        provider = part.metadata.get("description_provider", "unknown provider")
        description_line = f"Generated description provider: {provider}"
    return (
        f"Image file: {part.source.as_posix()}\n"
        f"{description_line}\n"
        "This text is a human or tool supplied description, not direct pixel understanding.\n\n"
        f"{part.text}"
    )
