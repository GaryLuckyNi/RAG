import unittest
from unittest import mock

from rag_app.retrieval import retrieve_contexts, retrieval_config


class FakeCollection:
    metadata = {"embedding_model": "test-model"}

    def query(self, **_kwargs):
        return {
            "documents": [["向量召回里排第一的普通内容"]],
            "metadatas": [[{"citation": "vector.md · 普通 · chunk 1", "source_path": "knowledge/vector.md"}]],
        }

    def get(self, **_kwargs):
        return {
            "documents": [
                "向量召回里排第一的普通内容",
                "问：如何重建索引？答：点击知识库里的重建按钮。",
            ],
            "metadatas": [
                {"citation": "vector.md · 普通 · chunk 1", "source_path": "knowledge/vector.md"},
                {"citation": "faq.md · FAQ · chunk 1", "source_path": "knowledge/faq.md"},
            ],
        }


class RetrievalConfigTest(unittest.TestCase):
    def test_retrieval_config_defaults(self):
        config = retrieval_config({})

        self.assertEqual(config.candidates, 12)
        self.assertEqual(config.context_limit, 4)
        self.assertEqual(config.context_max_chars, 4000)
        self.assertFalse(config.enable_hybrid)
        self.assertFalse(config.enable_rerank)
        self.assertFalse(config.enable_query_rewrite)
        self.assertFalse(config.enable_graph)
        self.assertEqual(config.dedupe_similarity_threshold, 0.92)
        self.assertEqual(config.max_chunks_per_source, 2)
        self.assertEqual(config.metadata_filter, {"visibility": "public"})
        self.assertEqual(
            config.to_trace_metadata(),
            {
                "candidates": 12,
                "context_limit": 4,
                "context_max_chars": 4000,
                "enable_hybrid": False,
                "enable_rerank": False,
                "enable_query_rewrite": False,
                "enable_graph": False,
                "dedupe_similarity_threshold": 0.92,
                "max_chunks_per_source": 2,
                "rerank_model": "BAAI/bge-reranker-base",
                "metadata_filter": {"visibility": "public"},
            },
        )

    def test_retrieval_config_accepts_true_flags(self):
        config = retrieval_config(
            {
                "RAG_ENABLE_HYBRID": "true",
                "RAG_ENABLE_RERANK": "yes",
                "RAG_ENABLE_QUERY_REWRITE": "1",
                "RAG_RETRIEVAL_CANDIDATES": "20",
                "RAG_CONTEXT_LIMIT": "6",
                "RAG_CONTEXT_MAX_CHARS": "1000",
                "RAG_DEDUPE_SIMILARITY": "0.8",
                "RAG_MAX_CHUNKS_PER_SOURCE": "1",
                "RAG_VISIBILITY": "internal",
                "RAG_DOC_TYPE": "policy",
            }
        )

        self.assertTrue(config.enable_hybrid)
        self.assertTrue(config.enable_rerank)
        self.assertTrue(config.enable_query_rewrite)
        self.assertEqual(config.candidates, 20)
        self.assertEqual(config.context_limit, 6)
        self.assertEqual(config.context_max_chars, 1000)
        self.assertEqual(config.dedupe_similarity_threshold, 0.8)
        self.assertEqual(config.max_chunks_per_source, 1)
        self.assertEqual(
            config.metadata_filter,
            {"$and": [{"visibility": "internal"}, {"doc_type": "policy"}]},
        )

    def test_retrieve_contexts_keeps_exact_question_match_before_rerank(self):
        with mock.patch("rag_app.retrievers.vector.embed_texts", return_value=[[0.1, 0.2]]):
            with mock.patch("rag_app.retrievers.orchestrator.score_contexts", return_value=[0.99, 0.01]):
                contexts = retrieve_contexts(
                    "如何重建索引？",
                    FakeCollection(),
                    {
                        "RAG_ENABLE_HYBRID": "true",
                        "RAG_ENABLE_RERANK": "true",
                        "RAG_CONTEXT_LIMIT": "1",
                        "RAG_VISIBILITY": "",
                    },
                )

        self.assertEqual(contexts[0]["source"], "faq.md · FAQ · chunk 1")


if __name__ == "__main__":
    unittest.main()
