import unittest

from rag_app.graph_evidence import GraphEvidence, format_graph_evidence, graph_sources


class GraphEvidenceTest(unittest.TestCase):
    def test_format_graph_evidence_is_prompt_friendly(self):
        evidence = [
            GraphEvidence(
                entity="RAG",
                relation="RELATED_TO",
                related_entity="检索增强生成",
                source="example.md · RAG 入门示例 · chunk 1",
                text_preview="RAG 是检索增强生成。",
            )
        ]

        formatted = format_graph_evidence(evidence)

        self.assertIn("[G1] Entity: RAG", formatted)
        self.assertIn("Relation: RELATED_TO -> 检索增强生成", formatted)
        self.assertIn("Source: example.md · RAG 入门示例 · chunk 1", formatted)
        self.assertIn("Evidence: RAG 是检索增强生成。", formatted)

    def test_format_graph_evidence_reports_empty_context(self):
        self.assertEqual(format_graph_evidence([]), "No graph evidence was retrieved.")

    def test_graph_sources_deduplicates_in_order(self):
        evidence = [
            GraphEvidence("RAG", "RELATED_TO", "LLM", "a.md · chunk 1", "a"),
            GraphEvidence("RAG", "RELATED_TO", "知识库", "a.md · chunk 1", "b"),
            GraphEvidence("LLM", "RELATED_TO", "知识库", "b.md · chunk 1", "c"),
        ]

        self.assertEqual(graph_sources(evidence), ["a.md · chunk 1", "b.md · chunk 1"])


if __name__ == "__main__":
    unittest.main()
