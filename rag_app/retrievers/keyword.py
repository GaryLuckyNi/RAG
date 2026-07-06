from rag_app.hybrid import bm25_search, exact_match_search, reciprocal_rank_fusion
from rag_app.retrievers.schemas import RetrievalHit, RetrievalQuery, RetrievalResult
from rag_app.retrievers.utils import context_id, context_source


class KeywordRetriever:
    name = "keyword"

    def retrieve(
        self,
        query: RetrievalQuery,
        collection: object,
        contexts: list[dict[str, object]],
    ) -> RetrievalResult:
        exact_contexts = exact_match_search(query.text, contexts, limit=query.context_limit)
        lexical_contexts = bm25_search(query.text, contexts, limit=query.candidates)
        fused = reciprocal_rank_fusion([exact_contexts, lexical_contexts], limit=query.candidates)
        return RetrievalResult(
            hits=[
                RetrievalHit(
                    id=context_id(context),
                    text=str(context.get("text", "")),
                    source=context_source(context),
                    metadata=dict(context),
                    score=float(context.get("score") or 0),
                    retriever=self.name,
                )
                for context in fused
            ]
        )
