from dataclasses import dataclass
from typing import Protocol


class AgentTools(Protocol):
    def retrieve_vector_context(self, question: str) -> list[dict[str, str]]:
        ...

    def retrieve_graph_context(self, question: str, vector_contexts: list[dict[str, str]]):
        ...

    def inspect_sources(self, vector_contexts: list[dict[str, str]], graph_evidence: list) -> list[str]:
        ...

    def answer_with_evidence(self, question: str, vector_contexts: list[dict[str, str]], graph_evidence: list) -> str:
        ...


@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = 4
    enable_trace: bool = True

    @classmethod
    def from_env(cls, environ: dict[str, str]) -> "AgentConfig":
        return cls(
            max_steps=int(environ.get("RAG_AGENT_MAX_STEPS", "4")),
            enable_trace=environ.get("RAG_ENABLE_AGENT_TRACE", "true").lower() not in {"0", "false", "no"},
        )


@dataclass(frozen=True)
class AgentStep:
    step_index: int
    thought: str
    action: str
    action_input: str
    observation: str

    def to_trace_metadata(self) -> dict[str, object]:
        return {
            "step_index": self.step_index,
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "observation": self.observation,
        }


@dataclass(frozen=True)
class AgentResult:
    answer: str
    sources: list[str]
    steps: list[AgentStep]
    vector_contexts: list[dict[str, str]]
    graph_evidence: list


def run_react_agent(question: str, tools: AgentTools, config: AgentConfig) -> AgentResult:
    steps: list[AgentStep] = []
    vector_contexts: list[dict[str, str]] = []
    graph_evidence = []
    sources: list[str] = []
    answer = ""

    if _can_step(steps, config):
        vector_contexts = tools.retrieve_vector_context(question)
        steps.append(
            AgentStep(
                len(steps) + 1,
                "Need vector context before answering.",
                "retrieve_vector_context",
                question,
                f"{len(vector_contexts)} vector contexts",
            )
        )
        if not vector_contexts:
            return AgentResult(answer, sources, steps, vector_contexts, graph_evidence)
    if _can_step(steps, config):
        graph_evidence = tools.retrieve_graph_context(question, vector_contexts)
        steps.append(
            AgentStep(
                len(steps) + 1,
                "Use graph evidence to expand entity relationships.",
                "retrieve_graph_context",
                question,
                f"{len(graph_evidence)} graph evidence items",
            )
        )
    if _can_step(steps, config):
        sources = tools.inspect_sources(vector_contexts, graph_evidence)
        steps.append(
            AgentStep(
                len(steps) + 1,
                "Inspect evidence sources before final answer.",
                "inspect_sources",
                f"{len(vector_contexts)} vector / {len(graph_evidence)} graph",
                f"{len(sources)} sources",
            )
        )
    if _can_step(steps, config):
        answer = tools.answer_with_evidence(question, vector_contexts, graph_evidence)
        steps.append(
            AgentStep(
                len(steps) + 1,
                "Answer using retrieved evidence.",
                "answer_with_evidence",
                question,
                f"{len(answer)} answer chars",
            )
        )

    return AgentResult(answer, sources, steps, vector_contexts, graph_evidence)


def _can_step(steps: list[AgentStep], config: AgentConfig) -> bool:
    return len(steps) < config.max_steps
