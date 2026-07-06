import tempfile
import unittest
from pathlib import Path

from rag_app.vector_index import (
    RetrievedChunk,
    VectorIndex,
    build_vector_index,
    load_vector_index,
    save_vector_index,
)


class VectorIndexTest(unittest.TestCase):
    def test_search_returns_highest_cosine_similarity_first(self):
        index = build_vector_index(
            chunks=[
                {"source": "rag.md#1", "text": "RAG retrieves context"},
                {"source": "python.md#1", "text": "Python command line"},
            ],
            embeddings=[
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            model_name="test-model",
        )

        results = index.search([0.9, 0.1], limit=1)

        self.assertEqual(
            results,
            [RetrievedChunk(source="rag.md#1", text="RAG retrieves context", score=0.9938837346736189)],
        )

    def test_save_and_load_round_trip(self):
        index = VectorIndex(
            model_name="test-model",
            chunks=[{"source": "a.md#1", "text": "hello rag"}],
            embeddings=[[0.1, 0.2, 0.3]],
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vector-index.json"
            save_vector_index(index, path)
            loaded = load_vector_index(path)

        self.assertEqual(loaded.model_name, "test-model")
        self.assertEqual(loaded.chunks, [{"source": "a.md#1", "text": "hello rag"}])
        self.assertEqual(loaded.embeddings, [[0.1, 0.2, 0.3]])

    def test_rejects_mismatched_chunks_and_embeddings(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            build_vector_index(
                chunks=[{"source": "a.md#1", "text": "hello"}],
                embeddings=[],
                model_name="test-model",
            )


if __name__ == "__main__":
    unittest.main()
