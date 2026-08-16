import tempfile
import unittest
from pathlib import Path

from rag_app.evals import EvaluationCase, RetrievalResult, evaluate_retrieval_results, load_eval_cases, reciprocal_rank, source_hit


class EvalsTest(unittest.TestCase):
    def test_load_eval_cases_from_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text(
                '{"question":"RAG 是什么？","expected_sources":["example.md · RAG 入门示例 · chunk 1"]}\n',
                encoding="utf-8",
            )

            cases = load_eval_cases(path)

        self.assertEqual(
            cases,
            [
                EvaluationCase(
                    question="RAG 是什么？",
                    expected_sources=("example.md · RAG 入门示例 · chunk 1",),
                )
            ],
        )

    def test_source_hit_matches_expected_sources_substring(self):
        results = [
            RetrievalResult(source="example.md · RAG 入门示例 · chunk 1", text="RAG content"),
        ]

        self.assertTrue(source_hit(("RAG 入门示例",), results))
        self.assertFalse(source_hit(("missing.md",), results))

    def test_reciprocal_rank_returns_inverse_rank(self):
        results = [
            RetrievalResult(source="a.md · chunk 1", text="A"),
            RetrievalResult(source="target.md · chunk 1", text="B"),
        ]

        self.assertEqual(reciprocal_rank(("target.md",), results), 0.5)
        self.assertEqual(reciprocal_rank(("missing.md",), results), 0.0)

    def test_evaluate_retrieval_results_reports_metrics(self):
        cases = [
            EvaluationCase(question="q1", expected_sources=("a.md",)),
            EvaluationCase(question="q2", expected_sources=("b.md",)),
        ]
        results_by_question = {
            "q1": [RetrievalResult(source="a.md · chunk 1", text="A")],
            "q2": [
                RetrievalResult(source="x.md · chunk 1", text="X"),
                RetrievalResult(source="b.md · chunk 1", text="B"),
            ],
        }

        metrics = evaluate_retrieval_results(cases, results_by_question, k=1)

        self.assertEqual(metrics["total"], 2)
        self.assertEqual(metrics["hits"], 2)
        self.assertEqual(metrics["recallAtK"], 0.5)
        self.assertEqual(metrics["sourceHitRate"], 1.0)
        self.assertEqual(metrics["mrr"], 0.75)


if __name__ == "__main__":
    unittest.main()
