import re
from collections import Counter
import math


def lexical_search(
    query: str,
    contexts: list[dict[str, str]],
    limit: int,
) -> list[dict[str, str]]:
    query_terms = _terms(query)
    scored = []
    for context in contexts:
        score = _lexical_score(query_terms, _terms(context["text"]))
        if score > 0:
            scored.append((score, context))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [context for _, context in scored[:limit]]


def bm25_search(
    query: str,
    contexts: list[dict[str, str]],
    limit: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, str]]:
    query_terms = _terms(query)
    if not query_terms or not contexts:
        return []

    document_terms = [_terms(context.get("text", "")) for context in contexts]
    document_lengths = [sum(terms.values()) for terms in document_terms]
    average_length = sum(document_lengths) / len(document_lengths) if document_lengths else 0
    document_frequency = Counter()
    for terms in document_terms:
        for term in terms:
            document_frequency[term] += 1

    scored = []
    total_documents = len(contexts)
    for context, terms, length in zip(contexts, document_terms, document_lengths):
        score = 0.0
        for term, query_count in query_terms.items():
            frequency = terms.get(term, 0)
            if frequency == 0:
                continue
            idf = math.log(1 + (total_documents - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            denominator = frequency + k1 * (1 - b + b * (length / average_length if average_length else 0))
            score += query_count * idf * ((frequency * (k1 + 1)) / denominator)
        if score > 0:
            scored.append((score, context))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [context for _, context in scored[:limit]]


def exact_match_search(
    query: str,
    contexts: list[dict[str, str]],
    limit: int,
) -> list[dict[str, str]]:
    normalized_query = _normalize_for_exact_match(query)
    if not normalized_query:
        return []

    scored = []
    for context in contexts:
        text = context.get("text", "")
        normalized_text = _normalize_for_exact_match(text)
        if normalized_query in normalized_text:
            scored.append((len(normalized_query), context))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [context for _, context in scored[:limit]]


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, str]]],
    limit: int,
    k: int = 60,
) -> list[dict[str, str]]:
    scores: dict[str, float] = {}
    contexts: dict[str, dict[str, str]] = {}

    for ranked in ranked_lists:
        for rank, context in enumerate(ranked, start=1):
            source = context["source"]
            contexts[source] = context
            scores[source] = scores.get(source, 0.0) + 1.0 / (k + rank)

    ordered_sources = sorted(scores, key=lambda source: scores[source], reverse=True)
    return [contexts[source] for source in ordered_sources[:limit]]


def _terms(text: str) -> Counter[str]:
    lowered = text.lower()
    words = re.findall(r"[a-z0-9]+", lowered)
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", lowered)
    chinese_bigrams = ["".join(pair) for pair in zip(chinese_chars, chinese_chars[1:])]
    return Counter(words + chinese_chars + chinese_bigrams)


def _normalize_for_exact_match(text: str) -> str:
    return "".join(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower()))


def _lexical_score(query_terms: Counter[str], document_terms: Counter[str]) -> float:
    if not query_terms or not document_terms:
        return 0.0
    score = 0.0
    for term, query_count in query_terms.items():
        if term in document_terms:
            score += query_count * document_terms[term]
    return score
