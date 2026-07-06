import unittest

from rag_app.diversity import apply_source_diversity


class DiversityTest(unittest.TestCase):
    def test_apply_source_diversity_limits_chunks_per_source_path(self):
        contexts = [
            {"source": "a.md · title · chunk 1", "source_path": "a.md", "text": "one"},
            {"source": "a.md · title · chunk 2", "source_path": "a.md", "text": "two"},
            {"source": "b.md · title · chunk 1", "source_path": "b.md", "text": "three"},
        ]

        diverse = apply_source_diversity(contexts, max_per_source=1)

        self.assertEqual(
            diverse,
            [
                {"source": "a.md · title · chunk 1", "source_path": "a.md", "text": "one"},
                {"source": "b.md · title · chunk 1", "source_path": "b.md", "text": "three"},
            ],
        )

    def test_apply_source_diversity_can_be_disabled(self):
        contexts = [
            {"source": "a.md · title · chunk 1", "source_path": "a.md", "text": "one"},
            {"source": "a.md · title · chunk 2", "source_path": "a.md", "text": "two"},
        ]

        self.assertEqual(apply_source_diversity(contexts, max_per_source=0), contexts)


if __name__ == "__main__":
    unittest.main()
