import unittest

from rag_app.graph_retrieval import graph_retrieval_config, retrieve_graph_evidence, seed_entities


class FakeGraphStore:
    def __init__(self):
        self.calls = []

    def query_related_evidence(self, normalized_names, limit):
        self.calls.append((normalized_names, limit))
        return [
            {
                "entity": "RAG",
                "relation": "RELATED_TO",
                "related_entity": "检索增强生成",
                "source": "example.md · RAG 入门示例 · chunk 1",
                "text_preview": "RAG 是检索增强生成。",
            }
        ]


class GraphRetrievalTest(unittest.TestCase):
    def test_graph_retrieval_config_defaults(self):
        config = graph_retrieval_config({})

        self.assertFalse(config.enabled)
        self.assertEqual(config.max_evidence, 8)

    def test_graph_retrieval_config_reads_max_evidence(self):
        config = graph_retrieval_config(
            {
                "RAG_ENABLE_GRAPH": "true",
                "NEO4J_URI": "bolt://localhost:7687",
                "NEO4J_USER": "neo4j",
                "NEO4J_PASSWORD": "secret",
                "RAG_GRAPH_MAX_EVIDENCE": "2",
            }
        )

        self.assertTrue(config.enabled)
        self.assertEqual(config.max_evidence, 2)

    def test_seed_entities_uses_question_and_contexts(self):
        contexts = [{"text": "# 知识库\nRAG 使用知识库。"}]

        seeds = seed_entities("RAG 是什么？", contexts)

        self.assertIn("rag", seeds)
        self.assertIn("知识库", seeds)

    def test_retrieve_graph_evidence_returns_empty_when_disabled(self):
        store = FakeGraphStore()

        evidence = retrieve_graph_evidence("RAG 是什么？", [], store, {})

        self.assertEqual(evidence, [])
        self.assertEqual(store.calls, [])

    def test_retrieve_graph_evidence_queries_store_and_converts_rows(self):
        store = FakeGraphStore()

        evidence = retrieve_graph_evidence(
            "RAG 是什么？",
            [{"text": "# RAG 入门示例\nRAG 是检索增强生成。"}],
            store,
            {"RAG_ENABLE_GRAPH": "true", "RAG_GRAPH_MAX_EVIDENCE": "3"},
        )

        self.assertEqual(store.calls[0][1], 3)
        self.assertEqual(evidence[0].entity, "RAG")
        self.assertEqual(evidence[0].relation, "RELATED_TO")
        self.assertEqual(evidence[0].related_entity, "检索增强生成")
        self.assertEqual(evidence[0].source, "example.md · RAG 入门示例 · chunk 1")


if __name__ == "__main__":
    unittest.main()
