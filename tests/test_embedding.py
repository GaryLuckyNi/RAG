import unittest
from unittest.mock import patch

from rag_app.embedding import (
    DEFAULT_EMBEDDING_MODEL,
    embed_texts,
    embedding_model,
    local_files_only,
    normalize_embeddings,
)


class EmbeddingTest(unittest.TestCase):
    def test_default_model_is_multilingual(self):
        self.assertEqual(DEFAULT_EMBEDDING_MODEL, "BAAI/bge-small-zh-v1.5")

    def test_normalize_embeddings_converts_nested_numbers_to_float_lists(self):
        embeddings = normalize_embeddings([[1, 2], [3.5, 4]])

        self.assertEqual(embeddings, [[1.0, 2.0], [3.5, 4.0]])

    def test_local_files_only_defaults_to_true(self):
        self.assertTrue(local_files_only({}))

    def test_local_files_only_accepts_true_environment_value(self):
        self.assertTrue(local_files_only({"RAG_EMBEDDING_LOCAL_ONLY": "true"}))

    def test_embed_texts_reuses_model_for_same_configuration(self):
        class FakeModel:
            def encode(self, texts, normalize_embeddings):
                return [[1, 2] for _ in texts]

        embedding_model.cache_clear()
        try:
            with patch.dict("os.environ", {}, clear=True), patch(
                "rag_app.embedding._sentence_transformer_class",
                return_value=unittest.mock.Mock(return_value=FakeModel()),
            ) as loader:
                self.assertEqual(embed_texts(["one"], model_name="fake"), [[1.0, 2.0]])
                self.assertEqual(embed_texts(["two"], model_name="fake"), [[1.0, 2.0]])

            loader.return_value.assert_called_once_with("fake", local_files_only=True)
        finally:
            embedding_model.cache_clear()


if __name__ == "__main__":
    unittest.main()
