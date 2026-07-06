import unittest

from rag_app.prompting import build_rag_prompt, unique_sources


class BuildRagPromptTest(unittest.TestCase):
    def test_prompt_contains_sources_context_and_question(self):
        prompt = build_rag_prompt(
            question="What is RAG?",
            contexts=[
                {"source": "intro.md", "text": "RAG retrieves relevant context."},
                {"source": "notes.txt", "text": "Then the model answers with evidence."},
            ],
        )

        self.assertIn("intro.md", prompt)
        self.assertIn("RAG retrieves relevant context.", prompt)
        self.assertIn("notes.txt", prompt)
        self.assertIn("What is RAG?", prompt)
        self.assertIn("If the context is not enough", prompt)

    def test_unique_sources_preserves_order_and_removes_duplicates(self):
        sources = unique_sources(
            [
                {"source": "a.md · title · chunk 1", "text": "one"},
                {"source": "b.md · title · chunk 1", "text": "two"},
                {"source": "a.md · title · chunk 1", "text": "three"},
            ]
        )

        self.assertEqual(sources, ["a.md · title · chunk 1", "b.md · title · chunk 1"])

    def test_build_graph_rag_prompt_contains_vector_and_graph_evidence(self):
        from rag_app.graph_evidence import GraphEvidence
        from rag_app.prompting import build_graph_rag_prompt

        prompt = build_graph_rag_prompt(
            "RAG 是什么？",
            [{"source": "example.md · chunk 1", "text": "RAG 是检索增强生成。"}],
            [
                GraphEvidence(
                    entity="RAG",
                    relation="RELATED_TO",
                    related_entity="知识库",
                    source="example.md · chunk 1",
                    text_preview="RAG 使用知识库。",
                )
            ],
        )

        self.assertIn("Vector Evidence:", prompt)
        self.assertIn("Graph Evidence:", prompt)
        self.assertIn("[G1] Entity: RAG", prompt)
        self.assertIn("Question: RAG 是什么？", prompt)


if __name__ == "__main__":
    unittest.main()
