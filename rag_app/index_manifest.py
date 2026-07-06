import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocumentManifestEntry:
    source_path: str
    content_hash: str
    chunk_count: int
    index_version: str


def build_manifest(documents: list[dict[str, object]]) -> dict[str, DocumentManifestEntry]:
    grouped: dict[str, dict[str, object]] = {}
    for document in documents:
        source_path = str(document["source_path"])
        text = str(document["text"])
        existing = grouped.setdefault(
            source_path,
            {
                "texts": [],
                "chunk_count": 0,
                "index_version": str(document["index_version"]),
            },
        )
        existing["texts"].append(text)
        existing["chunk_count"] = int(existing["chunk_count"]) + int(document["chunk_count"])
        existing["index_version"] = str(document["index_version"])
    manifest = {}
    for source_path, entry in grouped.items():
        manifest[source_path] = DocumentManifestEntry(
            source_path=source_path,
            content_hash=hash_text("\n\n".join(entry["texts"])),
            chunk_count=int(entry["chunk_count"]),
            index_version=str(entry["index_version"]),
        )
    return manifest


def changed_documents(
    old: dict[str, DocumentManifestEntry],
    new: dict[str, DocumentManifestEntry],
) -> list[str]:
    changed = []
    for source_path, new_entry in new.items():
        old_entry = old.get(source_path)
        if old_entry != new_entry:
            changed.append(source_path)
    return sorted(changed)


def removed_documents(
    old: dict[str, DocumentManifestEntry],
    new: dict[str, DocumentManifestEntry],
) -> list[str]:
    return sorted(source_path for source_path in old if source_path not in new)


def save_manifest(manifest: dict[str, DocumentManifestEntry], path: Path | str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {source: asdict(entry) for source, entry in sorted(manifest.items())}
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_manifest(path: Path | str) -> dict[str, DocumentManifestEntry]:
    source = Path(path)
    if not source.exists():
        return {}
    data = json.loads(source.read_text(encoding="utf-8"))
    return {
        key: DocumentManifestEntry(
            source_path=value["source_path"],
            content_hash=value["content_hash"],
            chunk_count=int(value["chunk_count"]),
            index_version=value.get("index_version", "legacy"),
        )
        for key, value in data.items()
    }


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
