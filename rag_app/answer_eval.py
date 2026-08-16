from dataclasses import dataclass


@dataclass(frozen=True)
class AnswerEvaluation:
    has_expected_sources: bool
    has_required_terms: bool
    passed: bool
    missing_terms: list[str]


def evaluate_answer(
    answer: str,
    expected_sources: tuple[str, ...] | list[str],
    must_contain: list[str],
) -> AnswerEvaluation:
    missing_terms = [term for term in must_contain if term not in answer]
    has_expected_sources = any(expected in answer for expected in expected_sources)
    has_required_terms = not missing_terms
    return AnswerEvaluation(
        has_expected_sources=has_expected_sources,
        has_required_terms=has_required_terms,
        passed=has_expected_sources and has_required_terms,
        missing_terms=missing_terms,
    )
