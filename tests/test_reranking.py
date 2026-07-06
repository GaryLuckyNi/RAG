import unittest
from unittest.mock import Mock, patch

from rag_app.reranking import DEFAULT_RERANK_MODEL, rerank_contexts, rerank_model, score_contexts


class RerankingTest(unittest.TestCase):
    def test_default_rerank_model_is_multilingual(self):
        self.assertEqual(DEFAULT_RERANK_MODEL, "BAAI/bge-reranker-base")

    def test_rerank_contexts_orders_by_score_descending(self):
        contexts = [
            {"source": "a.md · title · chunk 1", "text": "weak context"},
            {"source": "b.md · title · chunk 1", "text": "strong context"},
            {"source": "c.md · title · chunk 1", "text": "middle context"},
        ]

        reranked = rerank_contexts(contexts, scores=[0.1, 0.9, 0.5], limit=2)

        self.assertEqual(
            reranked,
            [
                {"source": "b.md · title · chunk 1", "text": "strong context", "rerank_score": "0.9"},
                {"source": "c.md · title · chunk 1", "text": "middle context", "rerank_score": "0.5"},
            ],
        )

    def test_rerank_contexts_rejects_mismatched_lengths(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            rerank_contexts([{"source": "a", "text": "one"}], scores=[], limit=1)

    def test_score_contexts_reuses_model_for_same_configuration(self):
        fake_model = Mock()
        fake_model.predict.return_value = [0.8]

        rerank_model.cache_clear()
        try:
            with patch.dict("os.environ", {}, clear=True), patch(
                "rag_app.reranking._cross_encoder_class",
                return_value=Mock(return_value=fake_model),
            ) as loader:
                contexts = [{"source": "a", "text": "Dify is an LLM app platform."}]

                self.assertEqual(score_contexts("what is dify", contexts, model_name="fake"), [0.8])
                self.assertEqual(score_contexts("what is dify", contexts, model_name="fake"), [0.8])

            loader.return_value.assert_called_once_with("fake", local_files_only=True)
        finally:
            rerank_model.cache_clear()


if __name__ == "__main__":
    unittest.main()
