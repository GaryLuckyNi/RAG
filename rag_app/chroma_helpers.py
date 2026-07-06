from typing import Any

from rag_app.metadata import readable_source


def contexts_from_chroma_results(results: dict[str, Any]) -> list[dict[str, str]]:
    documents = results.get("documents", [[]])[0] or []
    metadatas = results.get("metadatas", [[]])[0] or []

    contexts = []
    for text, metadata in zip(documents, metadatas):
        contexts.append(
            {
                "source": readable_source(metadata),
                "source_path": str(metadata.get("source_path", "")),
                "text": text,
            }
        )
    return contexts
