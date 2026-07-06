import unittest

from rag_app.semantic_diversity import select_semantically_diverse_contexts


class SemanticDiversityTest(unittest.TestCase):
    def test_selects_later_unique_context_when_early_candidates_are_duplicates(self):
        contexts = [
            {"source": "a.md · chunk 1", "text": "RAG retrieves context before answering."},
            {"source": "b.md · chunk 1", "text": "RAG retrieves context before answering!"},
            {"source": "c.md · chunk 1", "text": "Rerank scores candidate passages."},
        ]

        selected = select_semantically_diverse_contexts(
            contexts,
            limit=2,
            similarity_threshold=0.9,
        )

        self.assertEqual(
            [context["source"] for context in selected],
            ["a.md · chunk 1", "c.md · chunk 1"],
        )

    def test_backfills_duplicates_when_not_enough_unique_contexts_exist(self):
        contexts = [
            {"source": "a.md · chunk 1", "text": "same content"},
            {"source": "b.md · chunk 1", "text": "same content"},
        ]

        selected = select_semantically_diverse_contexts(
            contexts,
            limit=2,
            similarity_threshold=0.9,
        )

        self.assertEqual(selected, contexts)

    def test_can_be_disabled_with_threshold_above_one(self):
        contexts = [
            {"source": "a.md · chunk 1", "text": "same content"},
            {"source": "b.md · chunk 1", "text": "same content"},
        ]

        self.assertEqual(
            select_semantically_diverse_contexts(contexts, limit=1, similarity_threshold=1.1),
            [contexts[0]],
        )


if __name__ == "__main__":
    unittest.main()
