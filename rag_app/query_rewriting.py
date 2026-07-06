def rewrite_queries(question: str) -> list[str]:
    queries = [question]
    if "RAG" in question or "rag" in question.lower():
        queries.append(_replace_case_insensitive(question, "rag", "Retrieval-Augmented Generation"))
        queries.append(_replace_case_insensitive(question, "rag", "检索增强生成"))
    if "检索增强生成" in question:
        queries.append(question.replace("检索增强生成", "RAG"))
        queries.append(question.replace("检索增强生成", "Retrieval-Augmented Generation"))
    return _dedupe(queries)


def _replace_case_insensitive(text: str, old: str, new: str) -> str:
    lower = text.lower()
    index = lower.find(old.lower())
    if index == -1:
        return text
    return text[:index] + new + text[index + len(old) :]


def _dedupe(values: list[str]) -> list[str]:
    deduped = []
    seen = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped
