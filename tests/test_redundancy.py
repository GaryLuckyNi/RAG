import unittest

from rag_app.redundancy import dedupe_contexts


class RedundancyTest(unittest.TestCase):
    def test_dedupe_contexts_removes_exact_duplicate_sources(self):
        contexts = [
            {"source": "a.md · title · chunk 1", "text": "same"},
            {"source": "a.md · title · chunk 1", "text": "same"},
        ]

        self.assertEqual(dedupe_contexts(contexts), [contexts[0]])

    def test_dedupe_contexts_removes_highly_similar_text(self):
        contexts = [
            {"source": "a.md · title · chunk 1", "text": "RAG retrieves context before answering."},
            {"source": "b.md · title · chunk 1", "text": "RAG retrieves context before answering!"},
            {"source": "c.md · title · chunk 1", "text": "Python command line tools."},
        ]

        deduped = dedupe_contexts(contexts, similarity_threshold=0.9)

        self.assertEqual(
            deduped,
            [
                {"source": "a.md · title · chunk 1", "text": "RAG retrieves context before answering."},
                {"source": "c.md · title · chunk 1", "text": "Python command line tools."},
            ],
        )

    def test_dedupe_contexts_can_be_disabled_with_threshold_above_one(self):
        contexts = [
            {"source": "a.md · title · chunk 1", "text": "same"},
            {"source": "b.md · title · chunk 1", "text": "same"},
        ]

        self.assertEqual(dedupe_contexts(contexts, similarity_threshold=1.1), contexts)


if __name__ == "__main__":
    unittest.main()
