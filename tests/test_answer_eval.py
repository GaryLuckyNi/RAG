import unittest

from rag_app.answer_eval import AnswerEvaluation, evaluate_answer


class AnswerEvalTest(unittest.TestCase):
    def test_evaluate_answer_passes_when_answer_mentions_expected_sources_and_terms(self):
        result = evaluate_answer(
            answer="RAG 是检索增强生成。\n\nSources: example.md · RAG 入门示例 · chunk 1",
            expected_sources=("example.md · RAG 入门示例 · chunk 1",),
            must_contain=["检索增强生成"],
        )

        self.assertEqual(
            result,
            AnswerEvaluation(
                has_expected_sources=True,
                has_required_terms=True,
                passed=True,
                missing_terms=[],
            ),
        )

    def test_evaluate_answer_reports_missing_terms(self):
        result = evaluate_answer(
            answer="RAG 是一种技术。\n\nSources: example.md",
            expected_sources=("example.md",),
            must_contain=["检索增强生成"],
        )

        self.assertFalse(result.passed)
        self.assertEqual(result.missing_terms, ["检索增强生成"])


if __name__ == "__main__":
    unittest.main()
