import os
from functools import lru_cache

from rag_app.embedding import local_files_only


DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"


def score_contexts(
    question: str,
    contexts: list[dict[str, str]],
    model_name: str = DEFAULT_RERANK_MODEL,
) -> list[float]:
    """Score question/context pairs with a local cross-encoder reranker."""
    model = rerank_model(model_name, local_files_only(os.environ))
    pairs = [(question, context["text"]) for context in contexts]
    return [float(score) for score in model.predict(pairs)]


@lru_cache(maxsize=4)
def rerank_model(model_name: str, local_only: bool):
    model_class = _cross_encoder_class()
    return model_class(model_name, local_files_only=local_only)


def _cross_encoder_class():
    from sentence_transformers import CrossEncoder

    return CrossEncoder


def rerank_contexts(
    contexts: list[dict[str, str]],
    scores: list[float],
    limit: int,
) -> list[dict[str, str]]:
    if len(contexts) != len(scores):
        raise ValueError("contexts and scores must have the same length")

    scored = sorted(zip(scores, contexts), key=lambda item: item[0], reverse=True)
    reranked = []
    for score, context in scored[:limit]:
        enriched = dict(context)
        enriched["rerank_score"] = str(score)
        reranked.append(enriched)
    return reranked
