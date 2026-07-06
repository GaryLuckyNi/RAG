import os
from functools import lru_cache
from typing import Iterable


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"


def embed_texts(texts: list[str], model_name: str = DEFAULT_EMBEDDING_MODEL) -> list[list[float]]:
    """Embed texts with a local sentence-transformers model."""
    model = embedding_model(model_name, local_files_only(os.environ))
    embeddings = model.encode(texts, normalize_embeddings=True)
    return normalize_embeddings(embeddings)


@lru_cache(maxsize=4)
def embedding_model(model_name: str, local_only: bool):
    model_class = _sentence_transformer_class()
    return model_class(model_name, local_files_only=local_only)


def _sentence_transformer_class():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer


def normalize_embeddings(embeddings: Iterable[Iterable[float]]) -> list[list[float]]:
    return [[float(value) for value in row] for row in embeddings]


def local_files_only(environ: dict[str, str]) -> bool:
    return environ.get("RAG_EMBEDDING_LOCAL_ONLY", "true").lower() in {"1", "true", "yes"}
