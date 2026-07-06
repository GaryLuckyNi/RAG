import os
from pathlib import Path

import chromadb

from rag_app.chunking import chunk_document_part_text, markdown_chunk_text
from rag_app.document_parts import load_document_parts, render_document_part_text
from rag_app.embedding import DEFAULT_EMBEDDING_MODEL, embed_texts
from rag_app.entity_extraction import graph_record_for_chunk
from rag_app.graph_store import graph_config, graph_store_from_env
from rag_app.index_manifest import (
    build_manifest,
    changed_documents,
    load_manifest,
    removed_documents,
    save_manifest,
)
from rag_app.metadata import build_chunk_metadata, build_part_chunk_metadata


KNOWLEDGE_DIR = Path("knowledge")
DB_DIR = Path(".chroma")
COLLECTION_NAME = "knowledge_chunks"
MANIFEST_PATH = Path(".rag_manifest.json")
INDEX_VERSION = "markdown-section-v1"


def main() -> None:
    parts = load_document_parts(KNOWLEDGE_DIR)
    if not parts:
        raise SystemExit("No .md or .txt documents found in knowledge/. Add a file and try again.")

    chunks_by_source = {}
    graph_records_by_source = {}
    metadata_by_source = {}
    manifest_inputs = []

    for part in parts:
        part_text = render_document_part_text(part)
        document_chunks = chunks_for_part(part)
        source_path = part.source.as_posix()
        manifest_inputs.append(
            {
                "source_path": source_path,
                "text": part_text,
                "chunk_count": len(document_chunks),
                "index_version": INDEX_VERSION,
            }
        )
        chunks_by_source.setdefault(source_path, [])
        graph_records_by_source.setdefault(source_path, [])
        metadata_by_source[source_path] = build_part_chunk_metadata(part, 1)
        for chunk in document_chunks:
            chunk_index = len(chunks_by_source[source_path]) + 1
            chunk_id = f"{part.source.as_posix()}#{chunk_index}"
            metadata = build_part_chunk_metadata(part, chunk_index)
            graph_records_by_source[source_path].append(
                graph_record_for_chunk(
                    chunk_id=chunk_id,
                    source_path=source_path,
                    citation=metadata["citation"],
                    text=chunk,
                )
            )
            chunks_by_source[source_path].append(
                {
                    "id": chunk_id,
                    "text": chunk,
                    "metadata": metadata,
                }
            )

    old_manifest = load_manifest(MANIFEST_PATH)
    new_manifest = build_manifest(manifest_inputs)
    changed = changed_documents(old_manifest, new_manifest)
    removed = removed_documents(old_manifest, new_manifest)

    chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"embedding_model": DEFAULT_EMBEDDING_MODEL},
    )
    missing = missing_indexed_sources(new_manifest, indexed_source_paths(collection))
    if collection.count() == 0 and new_manifest:
        changed = sorted(new_manifest)
    elif missing:
        changed = sorted(set(changed) | set(missing))
    graph_changed, graph_removed, should_return_early = graph_sources_to_index(
        changed=changed,
        removed=removed,
        all_sources=sorted(new_manifest),
        graph_enabled=graph_config(os.environ).enabled,
    )

    if changed:
        print("Changed documents:")
        for source_path in changed:
            print(f"- {source_path}")
    if removed:
        print("Removed documents:")
        for source_path in removed:
            print(f"- {source_path}")
    if should_return_early:
        print("No document content changes detected; Chroma index is up to date.")
        return
    if not changed and not removed:
        print("No document content changes detected; Chroma index is up to date.")

    for source_path in removed + changed:
        collection.delete(where={"source_path": source_path})

    changed_chunks = [
        chunk
        for source_path in changed
        for chunk in chunks_by_source.get(source_path, [])
    ]
    if changed_chunks:
        texts = [chunk["text"] for chunk in changed_chunks]
        embeddings = embed_texts(texts, model_name=DEFAULT_EMBEDDING_MODEL)
        collection.add(
            ids=[chunk["id"] for chunk in changed_chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[chunk["metadata"] for chunk in changed_chunks],
        )
    graph_store = graph_store_from_env(os.environ)
    index_graph_records(
        graph_store=graph_store,
        changed_source_paths=graph_changed,
        removed_source_paths=graph_removed,
        graph_records_by_source=graph_records_by_source,
        metadata_by_source=metadata_by_source,
    )
    if changed or removed:
        save_manifest(new_manifest, MANIFEST_PATH)

    print(
        f"Indexed {len(changed_chunks)} changed chunks from {len(changed)} changed documents into {DB_DIR}."
    )


def graph_sources_to_index(
    changed: list[str],
    removed: list[str],
    all_sources: list[str],
    graph_enabled: bool,
) -> tuple[list[str], list[str], bool]:
    if changed or removed:
        return changed, removed, False
    if graph_enabled:
        return all_sources, [], False
    return [], [], True


def index_graph_records(
    graph_store,
    changed_source_paths: list[str],
    removed_source_paths: list[str],
    graph_records_by_source: dict[str, list],
    metadata_by_source: dict[str, dict[str, object]],
) -> None:
    graph_store.setup()
    try:
        for source_path in removed_source_paths + changed_source_paths:
            graph_store.delete_source(source_path)
        for source_path in changed_source_paths:
            metadata = metadata_by_source[source_path]
            graph_store.upsert_document(
                source_path=source_path,
                source_name=str(metadata["source_name"]),
                title=str(metadata["title"]),
                doc_type=str(metadata["doc_type"]),
                visibility=str(metadata["visibility"]),
            )
            for record in graph_records_by_source.get(source_path, []):
                chunk_index = int(record.chunk_id.rsplit("#", 1)[1])
                graph_store.upsert_chunk(
                    chunk_id=record.chunk_id,
                    source_path=record.source_path,
                    chunk_index=chunk_index,
                    citation=record.citation,
                    text_preview=record.text_preview,
                )
                for entity in record.entities:
                    graph_store.upsert_entity(
                        name=entity.name,
                        normalized_name=entity.normalized_name,
                        entity_type=entity.entity_type,
                    )
                    graph_store.link_chunk_entity(record.chunk_id, entity.normalized_name)
                for relation in record.relations:
                    graph_store.upsert_entity_relation(
                        relation.source,
                        relation.target,
                        relation.relation_type,
                    )
    finally:
        graph_store.close()


def chunks_for_document(source: Path, text: str) -> list[str]:
    if source.suffix.lower() == ".md":
        return markdown_chunk_text(text)
    return chunk_document_part_text(text, source_type=source.suffix.lower().lstrip("."))


def chunks_for_part(part) -> list[str]:
    text = render_document_part_text(part)
    return chunk_document_part_text(
        text,
        source_type=part.metadata.get("source_type", ""),
        part_type=part.kind,
    )


def indexed_source_paths(collection) -> set[str]:
    results = collection.get(include=["metadatas"])
    return {
        metadata.get("source_path")
        for metadata in results.get("metadatas", [])
        if metadata.get("source_path")
    }


def missing_indexed_sources(
    manifest: dict[str, dict[str, object]],
    indexed_sources: set[str],
) -> list[str]:
    return sorted(source_path for source_path in manifest if source_path not in indexed_sources)


if __name__ == "__main__":
    main()
