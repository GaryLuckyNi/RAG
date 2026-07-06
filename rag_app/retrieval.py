from rag_app.retrieval_config import RetrievalConfig, retrieval_config
from rag_app.retrievers.orchestrator import RetrieverOrchestrator


def retrieve_contexts(question: str, collection, environ: dict[str, str]) -> list[dict[str, object]]:
    return RetrieverOrchestrator().retrieve(question, collection, environ)


def retrieve_contexts_with_debug(question: str, collection, environ: dict[str, str]):
    return RetrieverOrchestrator().retrieve_with_metadata(question, collection, environ)


__all__ = ["RetrievalConfig", "retrieve_contexts", "retrieve_contexts_with_debug", "retrieval_config"]
