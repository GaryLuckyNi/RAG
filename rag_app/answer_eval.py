from dataclasses import dataclass


@dataclass(frozen=True)
class AnswerEvaluation:
    has_expected_source: bool
    has_required_terms: bool
    passed: bool
    missing_terms: list[str]


def evaluate_answer(
    answer: str,
    expected_source: str,
    must_contain: list[str],
) -> AnswerEvaluation:
    missing_terms = [term for term in must_contain if term not in answer]
    has_expected_source = expected_source in answer
    has_required_terms = not missing_terms
    return AnswerEvaluation(
        has_expected_source=has_expected_source,
        has_required_terms=has_required_terms,
        passed=has_expected_source and has_required_terms,
        missing_terms=missing_terms,
    )
