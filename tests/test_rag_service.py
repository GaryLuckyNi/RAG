import unittest

from rag_app.rag_service import (
    RagRetrieveRequest,
    RetrievalOptions,
    retrieve_evidence,
)
from rag_app.query_understanding.schemas import (
    ConversationMessage,
    ConversationPayload,
    QueryUnderstandingConfig,
    QueryUnderstandingStrategy,
)


class RagServiceTest(unittest.TestCase):
    def test_retrieve_evidence_returns_contexts_sources_metadata_and_no_answer(self):
        calls = []

        def fake_retrieve_contexts(query, collection, environ):
            calls.append((query, collection, environ))
            return [
                {
                    "source": "example.md · RAG 入门示例 · chunk 1",
                    "source_path": "knowledge/example.md",
                    "title": "RAG 入门示例",
                    "chunk_index": 1,
                    "score": 0.91,
                    "text": "RAG 是检索增强生成。",
                }
            ]

        result = retrieve_evidence(
            RagRetrieveRequest(query="RAG 是什么？"),
            collection=object(),
            environ={},
            retrieve_contexts_fn=fake_retrieve_contexts,
        )

        self.assertEqual(result.query.original, "RAG 是什么？")
        self.assertEqual(result.query.standalone, "RAG 是什么？")
        self.assertEqual(result.contexts[0].text, "RAG 是检索增强生成。")
        self.assertEqual(result.contexts[0].source.source_path, "knowledge/example.md")
        self.assertEqual(result.sources[0].citation, "example.md · RAG 入门示例 · chunk 1")
        self.assertEqual(result.metadata.context_count, 1)
        self.assertEqual(result.warnings, [])
        self.assertFalse(hasattr(result, "answer"))
        self.assertEqual(calls[0][0], "RAG 是什么？")

    def test_minimal_request_uses_default_retrieval_options(self):
        captured_environ = {}

        def fake_retrieve_contexts(query, collection, environ):
            captured_environ.update(environ)
            return [{"source": "a.md · A · chunk 1", "source_path": "knowledge/a.md", "text": "A"}]

        result = retrieve_evidence(
            RagRetrieveRequest(query="A 是什么？"),
            collection=object(),
            environ={},
            retrieve_contexts_fn=fake_retrieve_contexts,
        )

        self.assertEqual(captured_environ["RAG_RETRIEVAL_CANDIDATES"], "8")
        self.assertEqual(captured_environ["RAG_CONTEXT_LIMIT"], "4")
        self.assertEqual(captured_environ["RAG_CONTEXT_MAX_CHARS"], "4000")
        self.assertEqual(captured_environ["RAG_ENABLE_HYBRID"], "true")
        self.assertEqual(captured_environ["RAG_ENABLE_RERANK"], "true")
        self.assertEqual(captured_environ["RAG_ENABLE_QUERY_REWRITE"], "true")
        self.assertEqual(result.metadata.retrieval["retrievalTypes"], ["vector", "hybrid", "rerank"])

    def test_query_understanding_enabled_uses_standalone_query_for_retrieval(self):
        used_queries = []

        def fake_retrieve_contexts(query, collection, environ):
            used_queries.append(query)
            return [{"source": "rerank.md · Rerank · chunk 1", "source_path": "knowledge/rerank.md", "text": "rerank 有延迟成本。"}]

        result = retrieve_evidence(
            RagRetrieveRequest(
                query="它有什么缺点？",
                conversation=ConversationPayload(
                    messages=[
                        ConversationMessage(role="user", content="生产级 RAG 为什么需要 rerank？"),
                        ConversationMessage(role="assistant", content="rerank 可以提升候选 chunk 排序质量。"),
                    ]
                ),
                query_understanding=QueryUnderstandingConfig(strategy=QueryUnderstandingStrategy.SEMANTIC_FILTER),
            ),
            collection=object(),
            environ={},
            retrieve_contexts_fn=fake_retrieve_contexts,
        )

        self.assertEqual(used_queries, ["生产级 RAG 中 rerank 有什么缺点？"])
        self.assertEqual(result.query.original, "它有什么缺点？")
        self.assertEqual(result.query.standalone, "生产级 RAG 中 rerank 有什么缺点？")
        self.assertEqual(result.query_understanding.strategy, "semantic_filter")
        self.assertEqual(result.query_understanding.selected_message_indexes, [0, 1])

    def test_graph_rag_is_reserved_as_future_retrieval_type(self):
        def fake_retrieve_contexts(query, collection, environ):
            return [{"source": "a.md · A · chunk 1", "source_path": "knowledge/a.md", "text": "A"}]

        result = retrieve_evidence(
            RagRetrieveRequest(
                query="A 是什么？",
                retrieval=RetrievalOptions(graph_rag=True),
            ),
            collection=object(),
            environ={},
            retrieve_contexts_fn=fake_retrieve_contexts,
        )

        self.assertEqual(result.graph_evidence, [])
        self.assertEqual(result.warnings[0].code, "graph_retrieval_not_implemented")
        self.assertIn("graph", result.metadata.retrieval["retrievalTypes"])


if __name__ == "__main__":
    unittest.main()
