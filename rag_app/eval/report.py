from __future__ import annotations

import json
from pathlib import Path

from rag_app.eval.schemas import EvalRunResult, to_jsonable


def write_json_report(result: EvalRunResult, path: Path | str) -> None:
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(_report_payload(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_markdown_report(result: EvalRunResult, path: Path | str) -> None:
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_markdown_report(result), encoding="utf-8")


def render_markdown_report(result: EvalRunResult) -> str:
    lines = [
        "# RAG Eval 报告",
        "",
        f"- Run ID: `{result.run_id}`",
        f"- Case 数: {result.summary['total']}",
        f"- 通过率: {_pct(result.summary['passRate'])}",
        f"- Recall@K: {_pct(result.summary['retrieval.recallAtK'])}",
        f"- MRR: {result.summary['retrieval.mrr']:.3f}",
        f"- NDCG@K: {result.summary['retrieval.ndcgAtK']:.3f}",
        "",
        "## 分类汇总",
        "",
        "| 分类 | Case 数 | 通过率 | Recall@K | MRR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for category, metrics in result.by_category.items():
        lines.append(
            f"| {category} | {metrics['total']} | {_pct(metrics['passRate'])} | "
            f"{_pct(metrics['retrieval.recallAtK'])} | {metrics['retrieval.mrr']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Case 明细",
            "",
            "| ID | 状态 | 问题 | 命中文档数 | Top 来源 |",
            "| --- | --- | --- | ---: | --- |",
        ]
    )
    for item in result.case_results:
        status = "PASS" if item.passed else "FAIL"
        top_source = item.contexts[0].source if item.contexts else "<none>"
        question = item.case.question.replace("|", "\\|")
        lines.append(f"| {item.case.id} | {status} | {question} | {item.retrieval.hits} | {top_source} |")
    lines.append("")
    return "\n".join(lines)


def _report_payload(result: EvalRunResult) -> dict[str, object]:
    payload = to_jsonable(result)
    payload["caseResults"] = payload.pop("case_results")
    return payload


def _pct(value: float | int) -> str:
    return f"{float(value):.0%}"
