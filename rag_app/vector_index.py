import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    text: str
    score: float


@dataclass
class VectorIndex:
    model_name: str
    chunks: list[dict[str, str]]
    embeddings: list[list[float]]

    def search(self, query_embedding: list[float], limit: int = 4) -> list[RetrievedChunk]:
        scored = []
        for chunk, embedding in zip(self.chunks, self.embeddings):
            score = _cosine_similarity(query_embedding, embedding)
            scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(source=chunk["source"], text=chunk["text"], score=score)
            for score, chunk in scored[:limit]
        ]


def build_vector_index(
    chunks: list[dict[str, str]],
    embeddings: list[list[float]],
    model_name: str,
) -> VectorIndex:
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length")
    return VectorIndex(model_name=model_name, chunks=chunks, embeddings=embeddings)


def save_vector_index(index: VectorIndex, path: Path | str) -> None:
    target = Path(path)
    target.write_text(
        json.dumps(
            {
                "model_name": index.model_name,
                "chunks": index.chunks,
                "embeddings": index.embeddings,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def load_vector_index(path: Path | str) -> VectorIndex:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return VectorIndex(
        model_name=data["model_name"],
        chunks=data["chunks"],
        embeddings=data["embeddings"],
    )


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(left_value * right_value for left_value, right_value in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
