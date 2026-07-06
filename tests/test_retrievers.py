import unittest
from unittest.mock import patch

from rag_app.retrievers import (
    KeywordRetriever,
    KnowledgeGraphRetriever,
    RetrievalHit,
    RetrievalQuery,
    RetrieverOrchestrator,
)


class RetrieverSchemasTest(unittest.TestCase):
    def test_retrieval_hit_to_context_preserves_metadata(self):
        hit = RetrievalHit(
            id="knowledge/a.md#1",
            text="RAG content",
            source="a.md · RAG · chunk 1",
            metadata={"source_path": "knowledge/a.md", "title": "RAG", "chunk_index": 1},
            score=0.8,
            retriever="vector",
        )

        context = hit.to_context()

        self.assertEqual(context["source"], "a.md · RAG · chunk 1")
        self.assertEqual(context["source_path"], "knowledge/a.md")
        self.assertEqual(context["retriever"], "vector")
        self.assertEqual(context["score"], 0.8)


class KeywordRetrieverTest(unittest.TestCase):
    def test_keyword_retriever_combines_exact_and_lexical_results(self):
        retriever = KeywordRetriever()
        query = RetrievalQuery(
            text="RAG",
            rewritten=["RAG"],
            metadata_filter=None,
            candidates=3,
            context_limit=2,
        )
        contexts = [
            {"text": "RAG 是检索增强生成", "source": "a.md · chunk 1", "source_path": "a.md", "chunk_index": 1},
            {"text": "介绍 Retrieval Augmented Generation", "source": "b.md · chunk 1", "source_path": "b.md", "chunk_index": 1},
            {"text": "完全无关", "source": "c.md · chunk 1", "source_path": "c.md", "chunk_index": 1},
        ]

        result = retriever.retrieve(query, collection=None, contexts=contexts)

        self.assertEqual([hit.source for hit in result.hits], ["a.md · chunk 1"])
        self.assertEqual(result.hits[0].retriever, "keyword")


class KnowledgeGraphRetrieverTest(unittest.TestCase):
    def test_knowledge_graph_retriever_is_placeholder(self):
        query = RetrievalQuery(
            text="RAG 是什么？",
            rewritten=["RAG 是什么？"],
            metadata_filter=None,
            candidates=3,
            context_limit=2,
        )

        result = KnowledgeGraphRetriever().retrieve(query, collection=None, contexts=[])

        self.assertEqual(result.hits, [])
        self.assertEqual(result.warnings[0].code, "graph_retrieval_not_implemented")


class RetrieverOrchestratorTest(unittest.TestCase):
    def test_orchestrator_enables_keyword_when_hybrid_is_enabled(self):
        collection = FakeCollection(
            [
                {
                    "text": "RAG 是检索增强生成",
                    "source": "a.md · chunk 1",
                    "source_path": "a.md",
                    "chunk_index": 1,
                }
            ]
        )
        orchestrator = RetrieverOrchestrator(vector_retriever=FakeVectorRetriever())

        contexts = orchestrator.retrieve(
            "RAG",
            collection,
            {
                "RAG_ENABLE_HYBRID": "true",
                "RAG_ENABLE_RERANK": "false",
                "RAG_ENABLE_QUERY_REWRITE": "false",
            },
        )

        self.assertEqual(contexts[0]["source"], "a.md · chunk 1")

    def test_orchestrator_collects_graph_placeholder_warning(self):
        collection = FakeCollection([])
        orchestrator = RetrieverOrchestrator(vector_retriever=FakeVectorRetriever())

        result = orchestrator.retrieve_with_metadata(
            "RAG",
            collection,
            {
                "RAG_ENABLE_GRAPH": "true",
                "RAG_ENABLE_HYBRID": "false",
                "RAG_ENABLE_RERANK": "false",
                "RAG_ENABLE_QUERY_REWRITE": "false",
            },
        )

        self.assertEqual(result.contexts, [])
        self.assertEqual(result.warnings[0].code, "graph_retrieval_not_implemented")

    def test_orchestrator_debug_includes_retrieval_stages(self):
        collection = FakeCollection(
            [
                {
                    "text": "RAG 是检索增强生成",
                    "source": "a.md · chunk 1",
                    "source_path": "a.md",
                    "chunk_index": 1,
                }
            ]
        )
        orchestrator = RetrieverOrchestrator(vector_retriever=FakeVectorRetriever())

        result = orchestrator.retrieve_with_metadata(
            "RAG",
            collection,
            {
                "RAG_ENABLE_HYBRID": "false",
                "RAG_ENABLE_RERANK": "false",
                "RAG_ENABLE_QUERY_REWRITE": "false",
            },
        )

        self.assertIn("retrieverCandidates", result.debug["stages"])
        self.assertIn("rrf", result.debug["stages"])
        self.assertIn("contextPacking", result.debug["stages"])

    def test_orchestrator_selects_unique_later_candidate_when_top_candidates_are_duplicates(self):
        collection = FakeCollection([])
        orchestrator = RetrieverOrchestrator(vector_retriever=DuplicateHeavyVectorRetriever())

        contexts = orchestrator.retrieve(
            "如何优化召回结果？",
            collection,
            {
                "RAG_CONTEXT_LIMIT": "2",
                "RAG_RETRIEVAL_CANDIDATES": "3",
                "RAG_ENABLE_HYBRID": "false",
                "RAG_ENABLE_RERANK": "false",
                "RAG_ENABLE_QUERY_REWRITE": "false",
                "RAG_DEDUPE_SIMILARITY": "0.9",
            },
        )

        self.assertEqual(
            [context["source"] for context in contexts],
            ["a.md · chunk 1", "c.md · chunk 1"],
        )

    def test_retrieve_contexts_facade_uses_orchestrator(self):
        from rag_app.retrieval import retrieve_contexts

        with patch("rag_app.retrieval.RetrieverOrchestrator") as orchestrator_cls:
            orchestrator_cls.return_value.retrieve.return_value = [{"text": "ok"}]

            contexts = retrieve_contexts("RAG", collection=object(), environ={})

        self.assertEqual(contexts, [{"text": "ok"}])
        orchestrator_cls.return_value.retrieve.assert_called_once()


class FakeVectorRetriever:
    name = "vector"

    def retrieve(self, query, collection, contexts):
        return type(
            "Result",
            (),
            {
                "hits": [
                    RetrievalHit(
                        id="a.md#1",
                        text="RAG 是检索增强生成",
                        source="a.md · chunk 1",
                        metadata={
                            "text": "RAG 是检索增强生成",
                            "source": "a.md · chunk 1",
                            "source_path": "a.md",
                            "chunk_index": 1,
                        },
                        retriever="vector",
                    )
                ]
                if contexts
                else [],
                "warnings": [],
            },
        )()


class DuplicateHeavyVectorRetriever:
    name = "vector"

    def retrieve(self, query, collection, contexts):
        hits = [
            RetrievalHit(
                id="a.md#1",
                text="RAG retrieves context before answering.",
                source="a.md · chunk 1",
                metadata={"source": "a.md · chunk 1", "source_path": "a.md", "chunk_index": 1},
                retriever="vector",
            ),
            RetrievalHit(
                id="b.md#1",
                text="RAG retrieves context before answering!",
                source="b.md · chunk 1",
                metadata={"source": "b.md · chunk 1", "source_path": "b.md", "chunk_index": 1},
                retriever="vector",
            ),
            RetrievalHit(
                id="c.md#1",
                text="Rerank scores candidate passages.",
                source="c.md · chunk 1",
                metadata={"source": "c.md · chunk 1", "source_path": "c.md", "chunk_index": 1},
                retriever="vector",
            ),
        ]
        return type("Result", (), {"hits": hits, "warnings": []})()


class FakeCollection:
    metadata = {"embedding_model": "test-model"}

    def __init__(self, contexts):
        self.contexts = contexts

    def get(self, where=None, include=None):
        return {
            "documents": [context["text"] for context in self.contexts],
            "metadatas": [
                {key: value for key, value in context.items() if key != "text"}
                for context in self.contexts
            ],
        }


if __name__ == "__main__":
    unittest.main()
