import json
import tempfile
import unittest
from pathlib import Path

from rag_app.eval.context_eval import evaluate_contexts
from rag_app.eval.datasets import load_eval_dataset, load_eval_datasets, validate_eval_dataset
from rag_app.eval.regression import compare_metric_summaries, has_regressions, load_baseline_summary
from rag_app.eval.report import render_markdown_report, write_json_report
from rag_app.eval.retrieval_eval import evaluate_retrieval
from rag_app.eval.runner import run_retrieval_eval
from rag_app.eval.schemas import EvalCase, RetrievedContext


class EvalFrameworkTest(unittest.TestCase):
    def test_load_eval_dataset_supports_legacy_and_rich_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "question": "RAG 是什么？",
                                "expected_sources": ["rag.md"],
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            {
                                "id": "case-2",
                                "category": "routing",
                                "difficulty": "hard",
                                "question": "如何处理多轮噪声？",
                                "expected_sources": ["intent.md", "filter.md"],
                                "must_contain": ["语义过滤"],
                                "filters": {"docType": "markdown"},
                                "retrieval": {"topK": 8},
                            },
                            ensure_ascii=False,
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            cases = load_eval_dataset(path)

        self.assertEqual(cases[0].id, "case-1")
        self.assertEqual(cases[0].category, "general")
        self.assertEqual(cases[0].difficulty, "normal")
        self.assertEqual(cases[0].expected_sources, ("rag.md",))
        self.assertEqual(cases[1].id, "case-2")
        self.assertEqual(cases[1].expected_sources, ("intent.md", "filter.md"))
        self.assertEqual(cases[1].retrieval, {"topK": 8})

    def test_load_eval_datasets_uses_stable_default_ids_per_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "basic.jsonl"
            second = Path(tmp) / "hard.jsonl"
            first.write_text('{"question":"Q1","expected_sources":["a.md"]}\n', encoding="utf-8")
            second.write_text('{"question":"Q2","expected_sources":["b.md"]}\n', encoding="utf-8")

            cases = load_eval_datasets([first, second])

        self.assertEqual([case.id for case in cases], ["basic-1", "hard-1"])

    def test_validate_eval_dataset_reports_duplicate_ids_and_invalid_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text(
                "\n".join(
                    [
                        '{"id":"dup","category":"basic","difficulty":"normal","question":"Q","expected_sources":["a.md"]}',
                        '{"id":"dup","category":"unknown","difficulty":"impossible","question":"","expected_sources":[]}',
                        '{"question":"bad json"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            report = validate_eval_dataset(path)

        self.assertFalse(report.ok)
        self.assertEqual(report.case_count, 1)
        messages = "\n".join(error.message for error in report.errors)
        self.assertIn("duplicate id", messages)
        self.assertIn("invalid category", messages)
        self.assertIn("invalid difficulty", messages)
        self.assertIn("question is required", messages)
        self.assertIn("expected_sources must not be empty", messages)
        self.assertIn("invalid JSON", messages)

    def test_validate_eval_dataset_reports_invalid_nested_field_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "id": "case-1",
                        "category": "basic",
                        "difficulty": "normal",
                        "question": "Q",
                        "expected_sources": ["a.md"],
                        "must_contain": ["A"],
                        "must_not_contain": ["B"],
                        "filters": {"expired": "false"},
                        "retrieval": {
                            "preset": "unknown",
                            "topK": 0,
                            "candidates": "many",
                            "maxContextChars": -1,
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            report = validate_eval_dataset(path)

        self.assertFalse(report.ok)
        messages = "\n".join(error.message for error in report.errors)
        self.assertIn("filters.expired must be a boolean", messages)
        self.assertIn("retrieval.preset is invalid", messages)
        self.assertIn("retrieval.topK must be a positive integer", messages)
        self.assertIn("retrieval.candidates must be a positive integer", messages)
        self.assertIn("retrieval.maxContextChars must be a positive integer", messages)

    def test_evaluate_retrieval_reports_rank_metrics(self):
        case = EvalCase(
            id="case-1",
            question="Q",
            expected_sources=("b.md", "c.md"),
        )
        contexts = [
            RetrievedContext(source="a.md · chunk 1", text="A", score=0.9, rank=1),
            RetrievedContext(source="b.md · chunk 1", text="B", score=0.8, rank=2),
            RetrievedContext(source="c.md · chunk 1", text="C", score=0.7, rank=3),
        ]

        metrics = evaluate_retrieval(case, contexts, k=2)

        self.assertEqual(metrics.hits, 1)
        self.assertEqual(metrics.recall_at_k, 0.5)
        self.assertEqual(metrics.precision_at_k, 0.5)
        self.assertEqual(metrics.mrr, 0.5)
        self.assertAlmostEqual(metrics.ndcg_at_k, 0.3868528072)

    def test_evaluate_contexts_reports_size_and_duplicate_signals(self):
        contexts = [
            RetrievedContext(source="a.md · chunk 1", text="A" * 10, rank=1),
            RetrievedContext(source="a.md · chunk 2", text="A" * 10, rank=2),
            RetrievedContext(source="b.md · chunk 1", text="B" * 5, rank=3),
        ]

        metrics = evaluate_contexts(contexts)

        self.assertEqual(metrics.context_count, 3)
        self.assertEqual(metrics.context_chars, 25)
        self.assertAlmostEqual(metrics.duplicate_source_rate, 1 / 3)

    def test_run_retrieval_eval_summarizes_cases_and_groups(self):
        cases = [
            EvalCase(id="case-1", question="Q1", expected_sources=("a.md",), category="basic"),
            EvalCase(id="case-2", question="Q2", expected_sources=("missing.md",), category="basic"),
        ]

        def retrieve(case):
            return [
                RetrievedContext(source="a.md · chunk 1", text=case.question, rank=1),
            ]

        result = run_retrieval_eval(cases, retrieve_fn=retrieve, k=1)

        self.assertEqual(result.summary["total"], 2)
        self.assertEqual(result.summary["passRate"], 0.5)
        self.assertEqual(result.summary["retrieval.recallAtK"], 0.5)
        self.assertEqual(result.by_category["basic"]["total"], 2)
        self.assertFalse(result.case_results[1].passed)

    def test_reports_render_markdown_and_json(self):
        cases = [EvalCase(id="case-1", question="Q", expected_sources=("a.md",))]

        def retrieve(_case):
            return [RetrievedContext(source="a.md · chunk 1", text="A", rank=1)]

        result = run_retrieval_eval(cases, retrieve_fn=retrieve, k=1)
        markdown = render_markdown_report(result)

        self.assertIn("# RAG Eval 报告", markdown)
        self.assertIn("| case-1 | PASS |", markdown)

        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"
            write_json_report(result, report_path)
            data = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(data["summary"]["total"], 1)
        self.assertEqual(data["caseResults"][0]["case"]["id"], "case-1")

    def test_compare_metric_summaries_flags_regression(self):
        comparison = compare_metric_summaries(
            current={"retrieval.recallAtK": 0.7, "retrieval.mrr": 0.55},
            baseline={"retrieval.recallAtK": 0.8, "retrieval.mrr": 0.5},
            tolerance=0.02,
        )

        self.assertEqual(comparison["retrieval.recallAtK"]["status"], "regressed")
        self.assertEqual(comparison["retrieval.mrr"]["status"], "improved")

    def test_load_baseline_summary_reads_json_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            path.write_text(
                json.dumps(
                    {
                        "summary": {
                            "total": 10,
                            "retrieval.recallAtK": 0.9,
                            "retrieval.mrr": 0.8,
                            "note": "ignored",
                        }
                    }
                ),
                encoding="utf-8",
            )

            summary = load_baseline_summary(path)

        self.assertEqual(summary["total"], 10.0)
        self.assertEqual(summary["retrieval.recallAtK"], 0.9)
        self.assertNotIn("note", summary)

    def test_has_regressions_detects_any_regressed_metric(self):
        comparison = {
            "retrieval.recallAtK": {"status": "unchanged"},
            "retrieval.mrr": {"status": "regressed"},
        }

        self.assertTrue(has_regressions(comparison))


if __name__ == "__main__":
    unittest.main()
