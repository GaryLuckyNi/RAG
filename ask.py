import sys
import os
from time import perf_counter
from pathlib import Path

import chromadb
from dotenv import load_dotenv

from rag_app.errors import explain_openai_error
from rag_app.generation import deepseek_config, generate_answer
from rag_app.graph_evidence import graph_sources
from rag_app.graph_retrieval import retrieve_graph_evidence
from rag_app.graph_store import graph_store_from_env
from rag_app.prompting import build_graph_rag_prompt, build_rag_prompt, unique_sources
from rag_app.retrieval import retrieval_config, retrieve_contexts
from rag_app.tracing import TraceEvent, write_trace


DB_DIR = Path(".chroma")
COLLECTION_NAME = "knowledge_chunks"


def retrieve_optional_graph_evidence(question, contexts, environ):
    try:
        graph_store = graph_store_from_env(environ)
    except Exception as error:
        print(
            f"Warning: graph retrieval disabled because graph store could not be opened: {error}",
            file=sys.stderr,
        )
        return []
    try:
        return retrieve_graph_evidence(question, contexts, graph_store, environ)
    except Exception as error:
        print(f"Warning: graph retrieval failed; falling back to vector-only RAG: {error}", file=sys.stderr)
        return []
    finally:
        graph_store.close()


def main() -> None:
    load_dotenv()
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python ask.py "你的问题"')
    if not DB_DIR.exists():
        raise SystemExit("No Chroma vector database found. Run python ingest.py first.")

    question = " ".join(sys.argv[1:])
    started = perf_counter()
    try:
        config = deepseek_config(os.environ)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = chroma_client.get_collection(COLLECTION_NAME)
    contexts = retrieve_contexts(question, collection, os.environ)
    if not contexts:
        raise SystemExit("No relevant context found. Try adding more documents to knowledge/ and run python ingest.py.")

    graph_evidence = retrieve_optional_graph_evidence(question, contexts, os.environ)

    if graph_evidence:
        prompt = build_graph_rag_prompt(question, contexts, graph_evidence)
    else:
        prompt = build_rag_prompt(question, contexts)

    try:
        answer = generate_answer(prompt, config)
    except Exception as error:
        raise SystemExit(explain_openai_error(error)) from error

    print(answer)
    print("\nVerified retrieved sources:")
    sources = unique_sources(contexts)
    for source in graph_sources(graph_evidence):
        if source not in sources:
            sources.append(source)
    for source in sources:
        print(f"- {source}")
    write_trace(
        TraceEvent(
            kind="ask",
            question=question,
            sources=sources,
            metadata={
                **retrieval_config(os.environ).to_trace_metadata(),
                "duration_ms": round((perf_counter() - started) * 1000),
                "answer_chars": len(answer),
                "graph_evidence_count": len(graph_evidence),
            },
        )
    )


if __name__ == "__main__":
    main()
