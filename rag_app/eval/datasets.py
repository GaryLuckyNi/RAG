from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag_app.eval.schemas import EvalCase, EvalDatasetError, EvalDatasetReport
from rag_app.retrieval_presets import RetrievalPreset


ALLOWED_CATEGORIES = {
    "general",
    "basic",
    "hard",
    "filter",
    "context_quality",
    "answer_groundedness",
    "routing",
    "compare",
    "summary",
    "troubleshooting",
}
ALLOWED_DIFFICULTIES = {"easy", "normal", "hard"}


def load_eval_dataset(path: Path | str) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        data = json.loads(line)
        cases.append(_case_from_json(data, default_id=f"case-{line_number}"))
    return cases


def load_eval_datasets(paths: list[Path | str]) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for path_value in paths:
        path = Path(path_value)
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            data = json.loads(line)
            cases.append(_case_from_json(data, default_id=f"{path.stem}-{line_number}"))
    return cases


def validate_eval_dataset(path: Path | str) -> EvalDatasetReport:
    dataset_path = Path(path)
    errors: list[EvalDatasetError] = []
    warnings: list[EvalDatasetError] = []
    seen_ids: set[str] = set()
    case_count = 0

    for line_number, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(_error(dataset_path, line_number, f"invalid JSON: {exc.msg}"))
            continue
        if not isinstance(data, dict):
            errors.append(_error(dataset_path, line_number, "case must be a JSON object"))
            continue
        case_errors = _validate_case_data(data, default_id=f"case-{line_number}")
        errors.extend(_error(dataset_path, line_number, message) for message in case_errors)
        case_id = str(data.get("id") or f"case-{line_number}")
        if case_id in seen_ids:
            errors.append(_error(dataset_path, line_number, f"duplicate id: {case_id}"))
        seen_ids.add(case_id)
        if not case_errors:
            case_count += 1

    return EvalDatasetReport(
        path=str(dataset_path),
        case_count=case_count,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def _case_from_json(data: dict[str, Any], default_id: str) -> EvalCase:
    expected_sources = data.get("expected_sources")
    if not expected_sources:
        raise ValueError("Eval case must include expected_sources")

    return EvalCase(
        id=str(data.get("id") or default_id),
        question=str(data["question"]),
        expected_sources=tuple(str(source) for source in expected_sources),
        category=str(data.get("category") or "general"),
        difficulty=str(data.get("difficulty") or "normal"),
        expected_answer=data.get("expected_answer"),
        must_contain=tuple(str(item) for item in data.get("must_contain", [])),
        must_not_contain=tuple(str(item) for item in data.get("must_not_contain", [])),
        filters=dict(data.get("filters", {})),
        retrieval=dict(data.get("retrieval", {})),
        metadata=dict(data.get("metadata", {})),
    )


def _validate_case_data(data: dict[str, Any], default_id: str) -> list[str]:
    errors: list[str] = []
    question = data.get("question")
    if not isinstance(question, str) or not question.strip():
        errors.append("question is required")

    expected_sources = data.get("expected_sources")
    if (
        not isinstance(expected_sources, list)
        or not expected_sources
        or not all(isinstance(item, str) and item for item in expected_sources)
    ):
        errors.append("expected_sources must not be empty")

    category = str(data.get("category") or "general")
    if category not in ALLOWED_CATEGORIES:
        errors.append(f"invalid category: {category}")

    difficulty = str(data.get("difficulty") or "normal")
    if difficulty not in ALLOWED_DIFFICULTIES:
        errors.append(f"invalid difficulty: {difficulty}")

    if "filters" in data and not isinstance(data["filters"], dict):
        errors.append("filters must be an object")
    if "retrieval" in data and not isinstance(data["retrieval"], dict):
        errors.append("retrieval must be an object")
    if "must_contain" in data and not isinstance(data["must_contain"], list):
        errors.append("must_contain must be a list")
    if "must_not_contain" in data and not isinstance(data["must_not_contain"], list):
        errors.append("must_not_contain must be a list")

    if isinstance(data.get("filters"), dict):
        errors.extend(_validate_filters(data["filters"]))
    if isinstance(data.get("retrieval"), dict):
        errors.extend(_validate_retrieval(data["retrieval"]))

    case_id = data.get("id") or default_id
    if not isinstance(case_id, str) or not case_id.strip():
        errors.append("id must be a non-empty string")
    return errors


def _validate_filters(filters: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if "expired" in filters and not isinstance(filters["expired"], bool):
        errors.append("filters.expired must be a boolean")
    for key in ["visibility", "docType", "partType", "sourceType", "authorityLevel"]:
        if key in filters and not isinstance(filters[key], str):
            errors.append(f"filters.{key} must be a string")
    return errors


def _validate_retrieval(retrieval: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if "preset" in retrieval:
        allowed_presets = {preset.value for preset in RetrievalPreset}
        if retrieval["preset"] not in allowed_presets:
            errors.append("retrieval.preset is invalid")
    for key in ["topK", "candidates", "maxContextChars"]:
        if key in retrieval and not _is_positive_int(retrieval[key]):
            errors.append(f"retrieval.{key} must be a positive integer")
    return errors


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _error(path: Path, line: int, message: str) -> EvalDatasetError:
    return EvalDatasetError(path=str(path), line=line, message=message)
