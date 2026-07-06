from dataclasses import dataclass


@dataclass(frozen=True)
class PackingConfig:
    max_chars: int


def packing_config(environ: dict[str, str]) -> PackingConfig:
    return PackingConfig(max_chars=int(environ.get("RAG_CONTEXT_MAX_CHARS", "4000")))


def pack_contexts(contexts: list[dict[str, str]], max_chars: int) -> list[dict[str, str]]:
    packed = []
    used = 0
    for context in contexts:
        cost = len(context.get("source", "")) + len(context.get("text", ""))
        if used + cost <= max_chars or not packed:
            packed.append(context)
            used += cost
    return packed
