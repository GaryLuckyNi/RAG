import os
from pathlib import Path
from time import perf_counter

import chromadb
from dotenv import load_dotenv

from ask import COLLECTION_NAME, DB_DIR
from rag_app.answer_eval import evaluate_answer
from rag_app.errors import explain_openai_error
from rag_app.evals import load_eval_cases
from rag_app.generation import deepseek_config, generate_answer
from rag_app.prompting import build_rag_prompt, unique_sources
from rag_app.retrieval import retrieval_config, retrieve_contexts
from rag_app.tracing import TraceEvent, write_trace


EVAL_PATH = Path("evals/answers.jsonl")


def main() -> None:
    load_dotenv()
    if not DB_DIR.exists():
        raise SystemExit("No Chroma vector database found. Run python ingest.py first.")
    try:
        config = deepseek_config(os.environ)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    cases = load_answer_eval_cases(EVAL_PATH)
    chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = chroma_client.get_collection(COLLECTION_NAME)

    passed = 0
    for index, case in enumerate(cases, start=1):
        started = perf_counter()
        contexts = retrieve_contexts(case["question"], collection, os.environ)
        prompt = build_rag_prompt(case["question"], contexts)
        try:
            answer = generate_answer(prompt, config)
        except Exception as error:
            raise SystemExit(explain_openai_error(error)) from error

        verified_answer = append_verified_sources(answer, unique_sources(contexts))
        evaluation = evaluate_answer(
            verified_answer,
            expected_sources=case["expected_sources"],
            must_contain=case["must_contain"],
        )
        passed += int(evaluation.passed)
        status = "PASS" if evaluation.passed else "FAIL"
        print(f"[{status}] {index}. {case['question']}")
        print(f"  expected sources: {', '.join(case['expected_sources'])}")
        print(f"  has expected sources: {evaluation.has_expected_sources}")
        print(f"  missing terms: {evaluation.missing_terms or '<none>'}")
        write_trace(
            TraceEvent(
                kind="eval_answer",
                question=str(case["question"]),
                sources=unique_sources(contexts),
                metadata={
                    **retrieval_config(os.environ).to_trace_metadata(),
                    "duration_ms": round((perf_counter() - started) * 1000),
                    "expected_sources": case["expected_sources"],
                    "passed": evaluation.passed,
                    "missing_terms": evaluation.missing_terms,
                    "answer_chars": len(answer),
                },
            )
        )

    total = len(cases)
    rate = passed / total if total else 0
    print(f"\nAnswer eval pass rate: {passed}/{total} ({rate:.0%})")
    if passed != total:
        raise SystemExit(1)


def load_answer_eval_cases(path: Path) -> list[dict[str, object]]:
    import json

    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            data = json.loads(line)
            cases.append(
                {
                    "question": data["question"],
                    "expected_sources": list(data["expected_sources"]),
                    "must_contain": list(data.get("must_contain", [])),
                }
            )
    return cases


def append_verified_sources(answer: str, sources: list[str]) -> str:
    lines = [answer, "", "Verified retrieved sources:"]
    lines.extend(f"- {source}" for source in sources)
    return "\n".join(lines)


if __name__ == "__main__":
    main()
