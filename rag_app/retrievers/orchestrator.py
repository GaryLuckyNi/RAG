from dataclasses import dataclass

from rag_app.context_packing import pack_contexts
from rag_app.diversity import apply_source_diversity
from rag_app.hybrid import exact_match_search, reciprocal_rank_fusion
from rag_app.query_rewriting import rewrite_queries
from rag_app.redundancy import dedupe_contexts
from rag_app.reranking import rerank_contexts, score_contexts
from rag_app.retrieval_config import RetrievalConfig, retrieval_config
from rag_app.retrievers.keyword import KeywordRetriever
from rag_app.retrievers.knowledge_graph import KnowledgeGraphRetriever
from rag_app.retrievers.schemas import RetrievalQuery, RetrievalResult
from rag_app.retrievers.vector import VectorRetriever
from rag_app.semantic_diversity import select_semantically_diverse_contexts


@dataclass(frozen=True)
class OrchestratedRetrieval:
    contexts: list[dict[str, object]]
    warnings: list[object]
    debug: dict[str, object]


class RetrieverOrchestrator:
    def __init__(
        self,
        vector_retriever: VectorRetriever | None = None,
        keyword_retriever: KeywordRetriever | None = None,
        knowledge_graph_retriever: KnowledgeGraphRetriever | None = None,
    ) -> None:
        self.vector_retriever = vector_retriever or VectorRetriever()
        self.keyword_retriever = keyword_retriever or KeywordRetriever()
        self.knowledge_graph_retriever = knowledge_graph_retriever or KnowledgeGraphRetriever()

    def retrieve(self, question: str, collection: object, environ: dict[str, str]) -> list[dict[str, object]]:
        return self.retrieve_with_metadata(question, collection, environ).contexts

    def retrieve_with_metadata(
        self,
        question: str,
        collection: object,
        environ: dict[str, str],
    ) -> OrchestratedRetrieval:
        config = retrieval_config(environ)
        all_contexts = _all_collection_contexts(collection, config)
        rewritten = rewrite_queries(question) if config.enable_query_rewrite else [question]
        query = RetrievalQuery(
            text=question,
            rewritten=rewritten,
            metadata_filter=config.metadata_filter,
            candidates=config.candidates,
            context_limit=config.context_limit,
        )
        results = self._run_retrievers(query, collection, all_contexts, config)
        contexts, debug_stages = self._fuse_and_trim(results, question, config, all_contexts)
        warnings = [warning for result in results for warning in result.warnings]
        return OrchestratedRetrieval(
            contexts=contexts,
            warnings=warnings,
            debug={
                "retrievers": [result.hits[0].retriever for result in results if result.hits],
                "stages": {
                    "retrieverCandidates": [
                        {
                            "retriever": result.hits[0].retriever if result.hits else "unknown",
                            "count": len(result.hits),
                            "sources": _context_summaries([hit.to_context() for hit in result.hits]),
                        }
                        for result in results
                    ],
                    **debug_stages,
                },
            },
        )

    def _run_retrievers(
        self,
        query: RetrievalQuery,
        collection: object,
        all_contexts: list[dict[str, object]],
        config: RetrievalConfig,
    ) -> list[RetrievalResult]:
        results = [self.vector_retriever.retrieve(query, collection, all_contexts)]
        if config.enable_hybrid:
            results.append(self.keyword_retriever.retrieve(query, collection, all_contexts))
        if config.enable_graph:
            results.append(self.knowledge_graph_retriever.retrieve(query, collection, all_contexts))
        return results

    def _fuse_and_trim(
        self,
        results: list[RetrievalResult],
        question: str,
        config: RetrievalConfig,
        all_contexts: list[dict[str, object]],
    ) -> tuple[list[dict[str, object]], dict[str, object]]:
        ranked_lists = [[hit.to_context() for hit in result.hits] for result in results]
        contexts = reciprocal_rank_fusion(ranked_lists, limit=config.candidates)
        rrf_contexts = list(contexts)
        if config.enable_rerank and contexts:
            scores = score_contexts(question, contexts, model_name=config.rerank_model)
            contexts = rerank_contexts(contexts, scores=scores, limit=config.candidates)
        else:
            contexts = contexts[: config.candidates]
        reranked_contexts = list(contexts)

        exact_contexts = exact_match_search(question, all_contexts, limit=config.context_limit)
        if exact_contexts:
            contexts = _merge_contexts(exact_contexts, contexts, limit=config.candidates)

        contexts = dedupe_contexts(
            contexts,
            similarity_threshold=config.dedupe_similarity_threshold,
        )
        deduped_contexts = list(contexts)
        contexts = select_semantically_diverse_contexts(
            contexts,
            limit=config.context_limit,
            similarity_threshold=config.dedupe_similarity_threshold,
        )
        diverse_contexts = list(contexts)
        contexts = apply_source_diversity(
            contexts,
            max_per_source=config.max_chunks_per_source,
        )
        packed_contexts = pack_contexts(contexts, max_chars=config.context_max_chars)
        return packed_contexts, {
            "rrf": _context_summaries(rrf_contexts),
            "rerank": _context_summaries(reranked_contexts),
            "dedupe": _context_summaries(deduped_contexts),
            "semanticDiversity": _context_summaries(diverse_contexts),
            "contextPacking": _context_summaries(packed_contexts),
        }


def _all_collection_contexts(collection: object, config: RetrievalConfig) -> list[dict[str, object]]:
    from rag_app.chroma_helpers import contexts_from_chroma_results

    results = collection.get(where=config.metadata_filter, include=["documents", "metadatas"])
    documents = results.get("documents") or []
    metadatas = results.get("metadatas") or []
    return contexts_from_chroma_results({"documents": [documents], "metadatas": [metadatas]})


def _merge_contexts(
    preferred: list[dict[str, object]],
    remaining: list[dict[str, object]],
    limit: int,
) -> list[dict[str, object]]:
    merged = []
    seen = set()
    for context in preferred + remaining:
        source = context.get("source", "")
        if source in seen:
            continue
        seen.add(source)
        merged.append(context)
        if len(merged) == limit:
            break
    return merged


def _context_summaries(contexts: list[dict[str, object]], limit: int = 8) -> list[dict[str, object]]:
    return [
        {
            "source": context.get("source", ""),
            "sourcePath": context.get("source_path", ""),
            "score": context.get("score"),
            "retriever": context.get("retriever", ""),
        }
        for context in contexts[:limit]
    ]
