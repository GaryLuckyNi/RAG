import argparse
from pathlib import Path

from rag_app.eval.datasets import validate_eval_dataset


def main() -> None:
    args = _parse_args()
    failed = False
    for dataset in args.datasets:
        report = validate_eval_dataset(dataset)
        status = "OK" if report.ok else "FAIL"
        print(f"[{status}] {report.path}: {report.case_count} valid cases")
        for error in report.errors:
            print(f"  line {error.line}: {error.message}")
        for warning in report.warnings:
            print(f"  warning line {warning.line}: {warning.message}")
        failed = failed or not report.ok
    if failed:
        raise SystemExit(1)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate RAG eval JSONL datasets.")
    parser.add_argument("datasets", nargs="+", type=Path, help="One or more JSONL eval dataset paths.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
