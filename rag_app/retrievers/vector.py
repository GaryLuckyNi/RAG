from rag_app.chroma_helpers import contexts_from_chroma_results
from rag_app.embedding import embed_texts
from rag_app.hybrid import reciprocal_rank_fusion
from rag_app.retrievers.schemas import RetrievalHit, RetrievalQuery, RetrievalResult
from rag_app.retrievers.utils import context_id, context_source


class VectorRetriever:
    name = "vector"

    def retrieve(
        self,
        query: RetrievalQuery,
        collection: object,
        contexts: list[dict[str, object]],
    ) -> RetrievalResult:
        model_name = collection.metadata.get("embedding_model") if collection.metadata else None
        ranked_lists = []
        for query_text in query.rewritten:
            query_embedding = embed_texts([query_text], model_name=model_name)[0]
            vector_results = collection.query(
                query_embeddings=[query_embedding],
                n_results=query.candidates,
                where=query.metadata_filter,
                include=["documents", "metadatas"],
            )
            ranked_lists.append(contexts_from_chroma_results(vector_results))

        fused = reciprocal_rank_fusion(ranked_lists, limit=query.candidates)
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
