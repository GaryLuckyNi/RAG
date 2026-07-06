import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    text: str


@dataclass
class LocalIndex:
    chunks: list[dict[str, str]]

    def search(self, query: str, limit: int = 4) -> list[RetrievedChunk]:
        query_vector = _text_vector(query)
        scored = []
        for chunk in self.chunks:
            score = _cosine_similarity(query_vector, _text_vector(chunk["text"]))
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(source=chunk["source"], text=chunk["text"])
            for _, chunk in scored[:limit]
        ]


def build_local_index(chunks: list[dict[str, str]]) -> LocalIndex:
    return LocalIndex(chunks=chunks)


def save_local_index(index: LocalIndex, path: Path | str) -> None:
    target = Path(path)
    target.write_text(
        json.dumps({"chunks": index.chunks}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_local_index(path: Path | str) -> LocalIndex:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return LocalIndex(chunks=data["chunks"])


def _text_vector(text: str) -> Counter[str]:
    tokens = _tokens(text)
    return Counter(tokens)


def _tokens(text: str) -> list[str]:
    normalized = text.lower()
    words = re.findall(r"[a-z0-9]+", normalized)
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", normalized)
    chinese_bigrams = [
        "".join(pair) for pair in zip(chinese_chars, chinese_chars[1:])
    ]
    return words + chinese_chars + chinese_bigrams


def _cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    common = set(left) & set(right)
    dot = sum(left[token] * right[token] for token in common)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return dot / (left_norm * right_norm)
