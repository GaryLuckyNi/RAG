import sys

from rag_app.agent import AgentStep


DB_DIR = ".chroma"
COLLECTION_NAME = "knowledge_chunks"
NO_ANSWER_MESSAGE = "No answerable context found. Try adding more documents to knowledge/ and run python ingest.py."


def main() -> None:
    import os
    from pathlib import Path
    from time import perf_counter

    import chromadb
    from dotenv import load_dotenv

    from rag_app.agent import AgentConfig, run_react_agent
    from rag_app.agent_tools import DefaultAgentTools
    from rag_app.errors import explain_openai_error
    from rag_app.generation import deepseek_config
    from rag_app.retrieval import retrieval_config, retrieve_contexts
    from rag_app.tracing import TraceEvent, write_trace

    load_dotenv()
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python agent_ask.py "你的问题"')
    db_dir = Path(DB_DIR)
    if not db_dir.exists():
        raise SystemExit("No Chroma vector database found. Run python ingest.py first.")

    question = " ".join(sys.argv[1:])
    started = perf_counter()
    try:
        generation_config = deepseek_config(os.environ)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    chroma_client = chromadb.PersistentClient(path=str(db_dir))
    collection = chroma_client.get_collection(COLLECTION_NAME)
    tools = DefaultAgentTools(
        question_collection=collection,
        environ=os.environ,
        generation_config=generation_config,
        retrieve_contexts_fn=retrieve_contexts,
    )
    try:
        result = run_react_agent(question, tools, AgentConfig.from_env(os.environ))
    except Exception as error:
        raise SystemExit(explain_openai_error(error)) from error
    ensure_agent_result_is_answerable(result)

    print(result.answer)
    print("\nAgent trace:")
    print(format_agent_steps(result.steps))
    print("\nVerified retrieved sources:")
    for source in result.sources:
        print(f"- {source}")
    write_trace(
        TraceEvent(
            kind="agent_ask",
            question=question,
            sources=result.sources,
            metadata={
                **retrieval_config(os.environ).to_trace_metadata(),
                "duration_ms": round((perf_counter() - started) * 1000),
                "answer_chars": len(result.answer),
                "agent_steps": [step.to_trace_metadata() for step in result.steps],
                "graph_evidence_count": len(result.graph_evidence),
            },
        )
    )


def ensure_agent_result_is_answerable(result) -> None:
    if not result.answer or not result.sources:
        raise SystemExit(NO_ANSWER_MESSAGE)


def format_agent_steps(steps: list[AgentStep]) -> str:
    if not steps:
        return "No agent steps were recorded."

    blocks = []
    for step in steps:
        blocks.append(
            f"Step {step.step_index}\n"
            f"Thought: {step.thought}\n"
            f"Action: {step.action}\n"
            f"Action Input: {step.action_input}\n"
            f"Observation: {step.observation}"
        )
    return "\n\n".join(blocks)


if __name__ == "__main__":
    main()
