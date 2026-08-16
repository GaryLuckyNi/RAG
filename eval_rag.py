import argparse
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv

from ask import COLLECTION_NAME, DB_DIR
from rag_app.eval.datasets import load_eval_datasets
from rag_app.eval.regression import compare_metric_summaries, has_regressions, load_baseline_summary
from rag_app.eval.report import render_markdown_report, write_json_report, write_markdown_report
from rag_app.eval.runner import run_retrieval_eval
from rag_app.eval.schemas import EvalCase, RetrievedContext
from rag_app.retrieval import retrieval_config, retrieve_contexts
from rag_app.tracing import TraceEvent, write_trace


DEFAULT_DATASET = Path("evals/retrieval.jsonl")
DEFAULT_REPORT_DIR = Path("evals/reports")


def main() -> None:
    args = _parse_args()
    load_dotenv()

    if not DB_DIR.exists():
        raise SystemExit("No Chroma vector database found. Run python ingest.py first.")

    cases = load_eval_datasets(args.datasets)
    if not cases:
        raise SystemExit(f"No eval cases found: {', '.join(str(path) for path in args.datasets)}")

    chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = chroma_client.get_collection(COLLECTION_NAME)
    base_environ = dict(os.environ)
    k = args.k or retrieval_config(base_environ).context_limit

    def retrieve(case: EvalCase) -> list[RetrievedContext]:
        environ = _case_environ(base_environ, case)
        contexts = retrieve_contexts(case.question, collection, environ)
        retrieved = [
            RetrievedContext(
                source=str(context.get("source", "")),
                text=str(context.get("text", "")),
                score=_optional_float(context.get("score")),
                rank=index,
                metadata={key: value for key, value in context.items() if key not in {"source", "text", "score"}},
            )
            for index, context in enumerate(contexts, start=1)
        ]
        write_trace(
            TraceEvent(
                kind="eval_rag",
                question=case.question,
                sources=[context.source for context in retrieved],
                metadata={
                    **retrieval_config(environ).to_trace_metadata(),
                    "case_id": case.id,
                    "category": case.category,
                    "difficulty": case.difficulty,
                    "expected_sources": list(case.expected_sources),
                },
            )
        )
        return retrieved

    result = run_retrieval_eval(cases, retrieve_fn=retrieve, k=k)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.report_dir / f"{result.run_id}.json"
    markdown_path = args.report_dir / f"{result.run_id}.md"
    write_json_report(result, json_path)
    write_markdown_report(result, markdown_path)

    print(render_markdown_report(result))
    regression_failed = False
    if args.baseline_report:
        baseline_summary = load_baseline_summary(args.baseline_report)
        comparison = compare_metric_summaries(
            current=result.summary,
            baseline=baseline_summary,
            tolerance=args.regression_tolerance,
        )
        regression_failed = has_regressions(comparison)
        print(_render_regression_summary(comparison))
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    if args.fail_on_regression and (regression_failed or result.summary["passRate"] < 1.0):
        raise SystemExit(1)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run industrial-style RAG retrieval evals.")
    parser.add_argument(
        "--dataset",
        dest="datasets",
        action="append",
        type=Path,
        default=None,
        help="JSONL eval dataset path. Repeat this option to run multiple datasets.",
    )
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR, help="Directory for JSON/Markdown reports.")
    parser.add_argument("--k", type=int, default=None, help="K used for Recall@K, Precision@K and NDCG@K.")
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 when any case fails or baseline metrics regress. Useful for CI gates.",
    )
    parser.add_argument("--baseline-report", type=Path, default=None, help="Previous JSON report used as a baseline.")
    parser.add_argument(
        "--regression-tolerance",
        type=float,
        default=0.0,
        help="Allowed metric drop before it is marked as a regression.",
    )
    args = parser.parse_args()
    if args.datasets is None:
        args.datasets = [DEFAULT_DATASET]
    return args


def _case_environ(base_environ: dict[str, str], case: EvalCase) -> dict[str, str]:
    environ = dict(base_environ)
    retrieval_options = case.retrieval
    if "topK" in retrieval_options:
        environ["RAG_CONTEXT_LIMIT"] = str(retrieval_options["topK"])
    if "candidates" in retrieval_options:
        environ["RAG_RETRIEVAL_CANDIDATES"] = str(retrieval_options["candidates"])
    if "maxContextChars" in retrieval_options:
        environ["RAG_CONTEXT_MAX_CHARS"] = str(retrieval_options["maxContextChars"])
    return environ


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _render_regression_summary(comparison: dict[str, dict[str, float | str]]) -> str:
    lines = ["## Baseline 对比", "", "| 指标 | 当前 | 基线 | 变化 | 状态 |", "| --- | ---: | ---: | ---: | --- |"]
    for metric, item in comparison.items():
        lines.append(
            f"| {metric} | {item['current']:.3f} | {item['baseline']:.3f} | "
            f"{item['delta']:+.3f} | {item['status']} |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
