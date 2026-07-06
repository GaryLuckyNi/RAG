from rag_app.redundancy import _cosine_similarity, _text_vector


def select_semantically_diverse_contexts(
    contexts: list[dict[str, object]],
    limit: int,
    similarity_threshold: float,
) -> list[dict[str, object]]:
    if limit <= 0:
        return []

    selected = []
    skipped = []
    selected_vectors = []

    for context in contexts:
        if len(selected) == limit:
            break
        vector = _text_vector(str(context.get("text", "")))
        is_redundant = similarity_threshold <= 1.0 and any(
            _cosine_similarity(vector, selected_vector) >= similarity_threshold
            for selected_vector in selected_vectors
        )
        if is_redundant:
            skipped.append(context)
            continue
        selected.append(context)
        selected_vectors.append(vector)

    if len(selected) < limit:
        selected.extend(skipped[: limit - len(selected)])

    return selected
