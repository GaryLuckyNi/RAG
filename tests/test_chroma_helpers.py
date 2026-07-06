import unittest

from rag_app.chroma_helpers import contexts_from_chroma_results


class ChromaHelpersTest(unittest.TestCase):
    def test_contexts_from_chroma_results_keeps_source_and_text(self):
        results = {
            "documents": [["RAG retrieves useful context."]],
            "metadatas": [[{"citation": "example.md · RAG 入门 · chunk 1", "source_path": "knowledge/example.md"}]],
        }

        contexts = contexts_from_chroma_results(results)

        self.assertEqual(
            contexts,
            [
                {
                    "source": "example.md · RAG 入门 · chunk 1",
                    "source_path": "knowledge/example.md",
                    "text": "RAG retrieves useful context.",
                }
            ],
        )

    def test_contexts_from_empty_results_returns_empty_list(self):
        results = {"documents": [[]], "metadatas": [[]]}

        self.assertEqual(contexts_from_chroma_results(results), [])


if __name__ == "__main__":
    unittest.main()
