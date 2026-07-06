import math
import re
from collections import Counter


def dedupe_contexts(
    contexts: list[dict[str, str]],
    similarity_threshold: float = 0.92,
) -> list[dict[str, str]]:
    deduped = []
    seen_sources = set()
    seen_vectors: list[Counter[str]] = []

    for context in contexts:
        source = context.get("source", "")
        if source in seen_sources:
            continue

        vector = _text_vector(context.get("text", ""))
        if similarity_threshold <= 1.0 and any(
            _cosine_similarity(vector, seen) >= similarity_threshold
            for seen in seen_vectors
        ):
            continue

        seen_sources.add(source)
        seen_vectors.append(vector)
        deduped.append(context)

    return deduped


def _text_vector(text: str) -> Counter[str]:
    tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
    return Counter(tokens)


def _cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(left[token] * right[token] for token in set(left) & set(right))
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
