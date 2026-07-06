import unittest

from rag_app.query_understanding.schemas import (
    ConversationMessage,
    ConversationPayload,
    QueryUnderstandingConfig,
    QueryUnderstandingRequest,
    QueryUnderstandingStrategy,
)
from rag_app.query_understanding.service import understand_query


class QueryUnderstandingTest(unittest.TestCase):
    def test_disabled_returns_original_query(self):
        request = QueryUnderstandingRequest(
            query="它有什么缺点？",
            query_understanding=QueryUnderstandingConfig(strategy=QueryUnderstandingStrategy.OFF),
        )

        result = understand_query(request)

        self.assertEqual(result.original, "它有什么缺点？")
        self.assertEqual(result.standalone, "它有什么缺点？")
        self.assertEqual(result.selected_message_indexes, [])
        self.assertEqual(result.dropped_message_indexes, [])
        self.assertEqual(result.warnings, [])

    def test_semantic_filter_resolves_reference_from_relevant_history(self):
        request = QueryUnderstandingRequest(
            query="它有什么缺点？",
            conversation=ConversationPayload(
                messages=[
                    ConversationMessage(role="user", content="生产级 RAG 为什么需要 rerank？"),
                    ConversationMessage(role="assistant", content="rerank 可以提升候选 chunk 排序质量。"),
                ]
            ),
            query_understanding=QueryUnderstandingConfig(strategy=QueryUnderstandingStrategy.SEMANTIC_FILTER),
        )

        result = understand_query(request)

        self.assertEqual(result.standalone, "生产级 RAG 中 rerank 有什么缺点？")
        self.assertEqual(result.selected_message_indexes, [0, 1])
        self.assertEqual(result.dropped_message_indexes, [])
        self.assertIn("rerank", result.reason)

    def test_semantic_filter_drops_unrelated_history(self):
        request = QueryUnderstandingRequest(
            query="它有什么缺点？",
            conversation=ConversationPayload(
                messages=[
                    ConversationMessage(role="user", content="我昨天部署了 Redis。"),
                    ConversationMessage(role="assistant", content="Redis 常用于缓存。"),
                    ConversationMessage(role="user", content="生产级 RAG 为什么需要 rerank？"),
                    ConversationMessage(role="assistant", content="rerank 可以提升候选 chunk 排序质量。"),
                ]
            ),
            query_understanding=QueryUnderstandingConfig(
                strategy=QueryUnderstandingStrategy.SEMANTIC_FILTER,
                max_history_messages=4,
            ),
        )

        result = understand_query(request)

        self.assertEqual(result.standalone, "生产级 RAG 中 rerank 有什么缺点？")
        self.assertEqual(result.selected_message_indexes, [2, 3])
        self.assertEqual(result.dropped_message_indexes, [0, 1])

    def test_semantic_filter_falls_back_when_reference_is_unclear(self):
        request = QueryUnderstandingRequest(
            query="它有什么缺点？",
            conversation=ConversationPayload(
                messages=[
                    ConversationMessage(role="user", content="你好。"),
                    ConversationMessage(role="assistant", content="你好，我可以帮你学习 RAG。"),
                ]
            ),
            query_understanding=QueryUnderstandingConfig(strategy=QueryUnderstandingStrategy.SEMANTIC_FILTER),
        )

        result = understand_query(request)

        self.assertEqual(result.standalone, "它有什么缺点？")
        self.assertEqual(result.selected_message_indexes, [])
        self.assertEqual(result.dropped_message_indexes, [0, 1])
        self.assertEqual(result.warnings[0].code, "query_understanding_unclear")

    def test_strategy_enum_contains_only_off_and_semantic_filter(self):
        self.assertEqual(
            {strategy.value for strategy in QueryUnderstandingStrategy},
            {"off", "semantic_filter"},
        )


if __name__ == "__main__":
    unittest.main()
