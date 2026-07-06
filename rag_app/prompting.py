from rag_app.graph_evidence import GraphEvidence, format_graph_evidence


def build_rag_prompt(question: str, contexts: list[dict[str, str]]) -> str:
    """Build a prompt that asks the model to answer from retrieved context."""
    context_blocks = []
    for index, context in enumerate(contexts, start=1):
        source = context.get("source", "unknown source")
        text = context.get("text", "")
        context_blocks.append(f"[{index}] Source: {source}\n{text}")

    joined_context = "\n\n".join(context_blocks) or "No context was retrieved."
    return (
        "You are a careful RAG assistant. Answer the user's question using only "
        "the context below. If the context is not enough, say you do not know.\n\n"
        f"Context:\n{joined_context}\n\n"
        f"Question: {question}\n\n"
        "Answer in Chinese. Include a short 'Sources' section listing the source names you used."
    )


def build_graph_rag_prompt(
    question: str,
    contexts: list[dict[str, str]],
    graph_evidence: list[GraphEvidence],
) -> str:
    vector_blocks = []
    for index, context in enumerate(contexts, start=1):
        source = context.get("source", "unknown source")
        text = context.get("text", "")
        vector_blocks.append(f"[{index}] Source: {source}\n{text}")
    vector_context = "\n\n".join(vector_blocks) or "No vector evidence was retrieved."
    graph_context = format_graph_evidence(graph_evidence)
    return (
        "You are a careful GraphRAG assistant. Answer the user's question using only "
        "the vector and graph evidence below. If the evidence is not enough, say you do not know.\n\n"
        f"Vector Evidence:\n{vector_context}\n\n"
        f"Graph Evidence:\n{graph_context}\n\n"
        f"Question: {question}\n\n"
        "Answer in Chinese. Include a short 'Sources' section listing the source names you used. "
        "If graph evidence is only based on entity co-occurrence, treat it as supporting context, not as a guaranteed fact."
    )


def unique_sources(contexts: list[dict[str, str]]) -> list[str]:
    sources = []
    seen = set()
    for context in contexts:
        source = context.get("source", "unknown source")
        if source in seen:
            continue
        seen.add(source)
        sources.append(source)
    return sources
