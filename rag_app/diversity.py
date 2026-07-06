from collections import defaultdict


def apply_source_diversity(
    contexts: list[dict[str, str]],
    max_per_source: int,
) -> list[dict[str, str]]:
    if max_per_source <= 0:
        return contexts

    counts: dict[str, int] = defaultdict(int)
    diverse = []
    for context in contexts:
        source_key = context.get("source_path") or context.get("source") or "unknown"
        if counts[source_key] >= max_per_source:
            continue
        counts[source_key] += 1
        diverse.append(context)
    return diverse
