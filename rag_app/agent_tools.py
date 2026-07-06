from dataclasses import dataclass
from typing import Callable

from rag_app.generation import DeepSeekConfig, generate_answer
from rag_app.graph_evidence import GraphEvidence, graph_sources
from rag_app.graph_retrieval import retrieve_graph_evidence
from rag_app.graph_store import graph_store_from_env
from rag_app.prompting import build_graph_rag_prompt, build_rag_prompt, unique_sources


def merge_sources(first: list[str], second: list[str]) -> list[str]:
    merged = []
    seen = set()
    for source in first + second:
        if source in seen:
            continue
        seen.add(source)
        merged.append(source)
    return merged


def inspect_sources(vector_contexts: list[dict[str, str]], graph_evidence: list[GraphEvidence]) -> list[str]:
    return merge_sources(unique_sources(vector_contexts), graph_sources(graph_evidence))


@dataclass
class DefaultAgentTools:
    question_collection: object
    environ: dict[str, str]
    generation_config: DeepSeekConfig
    retrieve_contexts_fn: Callable
    generate_answer_fn: Callable = generate_answer

    def retrieve_vector_context(self, question: str) -> list[dict[str, str]]:
        return self.retrieve_contexts_fn(question, self.question_collection, self.environ)

    def retrieve_graph_context(self, question: str, vector_contexts: list[dict[str, str]]) -> list[GraphEvidence]:
        graph_store = None
        try:
            graph_store = graph_store_from_env(self.environ)
            return retrieve_graph_evidence(question, vector_contexts, graph_store, self.environ)
        except Exception:
            return []
        finally:
            if graph_store is not None:
                graph_store.close()

    def inspect_sources(self, vector_contexts: list[dict[str, str]], graph_evidence: list[GraphEvidence]) -> list[str]:
        return inspect_sources(vector_contexts, graph_evidence)

    def answer_with_evidence(
        self,
        question: str,
        vector_contexts: list[dict[str, str]],
        graph_evidence: list[GraphEvidence],
    ) -> str:
        if graph_evidence:
            prompt = build_graph_rag_prompt(question, vector_contexts, graph_evidence)
        else:
            prompt = build_rag_prompt(question, vector_contexts)
        return self.generate_answer_fn(prompt, self.generation_config)
