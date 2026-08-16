import os
from pathlib import Path
from time import perf_counter

import chromadb
from dotenv import load_dotenv

from ask import COLLECTION_NAME, DB_DIR
from rag_app.evals import RetrievalResult, evaluate_retrieval_results, load_eval_cases, source_hit
from rag_app.prompting import unique_sources
from rag_app.retrieval import retrieval_config, retrieve_contexts
from rag_app.tracing import TraceEvent, write_trace


EVAL_PATH = Path("evals/retrieval.jsonl")


def main() -> None:
    load_dotenv()
    if not DB_DIR.exists():
        raise SystemExit("No Chroma vector database found. Run python ingest.py first.")

    cases = load_eval_cases(EVAL_PATH)
    chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = chroma_client.get_collection(COLLECTION_NAME)

    passed = 0
    results_by_question = {}
    for index, case in enumerate(cases, start=1):
        started = perf_counter()
        contexts = retrieve_contexts(case.question, collection, os.environ)
        results = [
            RetrievalResult(source=context["source"], text=context["text"])
            for context in contexts
        ]
        results_by_question[case.question] = results
        hit = source_hit(case.expected_sources, results)
        passed += int(hit)
        status = "PASS" if hit else "FAIL"
        sources = ", ".join(result.source for result in results) or "<none>"
        print(f"[{status}] {index}. {case.question}")
        print(f"  expected: {', '.join(case.expected_sources)}")
        print(f"  retrieved: {sources}")
        write_trace(
            TraceEvent(
                kind="eval_retrieval",
                question=case.question,
                sources=unique_sources(contexts),
                metadata={
                    **retrieval_config(os.environ).to_trace_metadata(),
                    "duration_ms": round((perf_counter() - started) * 1000),
                    "expected_sources": list(case.expected_sources),
                    "hit": hit,
                },
            )
        )

    total = len(cases)
    rate = passed / total if total else 0
    print(f"\nRetrieval hit rate: {passed}/{total} ({rate:.0%})")
    metrics = evaluate_retrieval_results(
        cases,
        results_by_question,
        k=retrieval_config(os.environ).context_limit,
    )
    print(f"Recall@K: {metrics['recallAtK']:.0%}")
    print(f"MRR: {metrics['mrr']:.3f}")
    print(f"Source hit rate: {metrics['sourceHitRate']:.0%}")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
