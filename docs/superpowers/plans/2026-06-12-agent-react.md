# Agent ReAct Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a lightweight ReAct-style agent layer that can call vector retrieval, graph retrieval, source inspection, and final answer tools.

**Architecture:** Keep the agent as orchestration only. `agent_tools.py` owns tool contracts and default tool implementations, `agent.py` owns the ReAct step loop and trace data, and `agent_ask.py` is a thin CLI entry point. The current `ask.py` remains available for direct RAG/GraphRAG without agent orchestration.

**Tech Stack:** Python, `unittest`, existing Chroma/Neo4j/DeepSeek modules.

---

## Scope

This plan implements Phase 3 only:

- Tool dataclasses and registry.
- Deterministic ReAct loop with readable trace steps.
- Default tools backed by existing vector retrieval, graph retrieval, and prompt/generation modules.
- `agent_ask.py` CLI.
- README and `.env.example` additions for agent settings.

This plan intentionally does not implement:

- LLM-decided dynamic tool planning.
- FastAPI `/api/agent/chat`.
- Multimodal tools.
- LangChain or LangGraph.

## File Structure

- Create `rag_app/agent_tools.py`
  - Tool protocol, tool result dataclass, source inspection, default tool factory.
- Create `rag_app/agent.py`
  - `AgentStep`, `AgentResult`, `AgentConfig`, deterministic ReAct loop.
- Create `agent_ask.py`
  - CLI entry point using the agent.
- Modify `.env.example` and `README.md`
  - Documents `RAG_AGENT_MAX_STEPS` and how to run `agent_ask.py`.
- Create tests:
  - `tests/test_agent_tools.py`
  - `tests/test_agent.py`
  - `tests/test_agent_ask.py`

---

### Task 1: Agent Core Types And Deterministic Loop

**Files:**
- Create: `rag_app/agent.py`
- Test: `tests/test_agent.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_agent.py`:

```python
import unittest

from rag_app.agent import AgentConfig, AgentStep, run_react_agent


class FakeTools:
    def __init__(self):
        self.calls = []

    def retrieve_vector_context(self, question):
        self.calls.append(("retrieve_vector_context", question))
        return [{"source": "example.md · chunk 1", "text": "RAG 是检索增强生成。"}]

    def retrieve_graph_context(self, question, vector_contexts):
        self.calls.append(("retrieve_graph_context", question, len(vector_contexts)))
        return []

    def inspect_sources(self, vector_contexts, graph_evidence):
        self.calls.append(("inspect_sources", len(vector_contexts), len(graph_evidence)))
        return ["example.md · chunk 1"]

    def answer_with_evidence(self, question, vector_contexts, graph_evidence):
        self.calls.append(("answer_with_evidence", question, len(vector_contexts), len(graph_evidence)))
        return "RAG 是检索增强生成。"


class AgentTest(unittest.TestCase):
    def test_agent_config_defaults(self):
        config = AgentConfig.from_env({})

        self.assertEqual(config.max_steps, 4)
        self.assertTrue(config.enable_trace)

    def test_run_react_agent_calls_tools_in_order_and_records_steps(self):
        tools = FakeTools()

        result = run_react_agent("RAG 是什么？", tools, AgentConfig(max_steps=4, enable_trace=True))

        self.assertEqual(result.answer, "RAG 是检索增强生成。")
        self.assertEqual(result.sources, ["example.md · chunk 1"])
        self.assertEqual(
            [step.action for step in result.steps],
            [
                "retrieve_vector_context",
                "retrieve_graph_context",
                "inspect_sources",
                "answer_with_evidence",
            ],
        )
        self.assertEqual(tools.calls[0], ("retrieve_vector_context", "RAG 是什么？"))

    def test_run_react_agent_respects_max_steps(self):
        tools = FakeTools()

        result = run_react_agent("RAG 是什么？", tools, AgentConfig(max_steps=2, enable_trace=True))

        self.assertEqual(result.answer, "")
        self.assertEqual([step.action for step in result.steps], ["retrieve_vector_context", "retrieve_graph_context"])
        self.assertEqual(result.sources, [])

    def test_agent_step_to_trace_metadata(self):
        step = AgentStep(
            step_index=1,
            thought="Need vector context.",
            action="retrieve_vector_context",
            action_input="RAG 是什么？",
            observation="1 vector contexts",
        )

        self.assertEqual(
            step.to_trace_metadata(),
            {
                "step_index": 1,
                "thought": "Need vector context.",
                "action": "retrieve_vector_context",
                "action_input": "RAG 是什么？",
                "observation": "1 vector contexts",
            },
        )


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run red test**

Run:

```bash
.venv/bin/python -m unittest tests/test_agent.py -v
```

Expected:

```text
ModuleNotFoundError: No module named 'rag_app.agent'
```

- [ ] **Step 3: Implement `rag_app/agent.py`**

Create:

```python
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
```

- [ ] **Step 4: Run green test**

Run:

```bash
.venv/bin/python -m unittest tests/test_agent.py -v
```

Expected: `OK`.

---

### Task 2: Default Agent Tools

**Files:**
- Create: `rag_app/agent_tools.py`
- Test: `tests/test_agent_tools.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_agent_tools.py`:

```python
import unittest

from rag_app.agent_tools import inspect_sources, merge_sources
from rag_app.graph_evidence import GraphEvidence


class AgentToolsTest(unittest.TestCase):
    def test_merge_sources_preserves_order_and_deduplicates(self):
        sources = merge_sources(
            ["a.md · chunk 1", "b.md · chunk 1"],
            ["b.md · chunk 1", "c.md · chunk 1"],
        )

        self.assertEqual(sources, ["a.md · chunk 1", "b.md · chunk 1", "c.md · chunk 1"])

    def test_inspect_sources_merges_vector_and_graph_sources(self):
        vector_contexts = [{"source": "vector.md · chunk 1", "text": "vector"}]
        graph_evidence = [GraphEvidence("RAG", "RELATED_TO", "知识库", "graph.md · chunk 1", "graph")]

        sources = inspect_sources(vector_contexts, graph_evidence)

        self.assertEqual(sources, ["vector.md · chunk 1", "graph.md · chunk 1"])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run red test**

Run:

```bash
.venv/bin/python -m unittest tests/test_agent_tools.py -v
```

Expected: missing module.

- [ ] **Step 3: Implement source helpers and default tools class**

Create `rag_app/agent_tools.py`:

```python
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
        graph_store = graph_store_from_env(self.environ)
        try:
            return retrieve_graph_evidence(question, vector_contexts, graph_store, self.environ)
        except Exception:
            return []
        finally:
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
```

- [ ] **Step 4: Run green test**

Run:

```bash
.venv/bin/python -m unittest tests/test_agent_tools.py -v
```

Expected: `OK`.

---

### Task 3: Agent CLI

**Files:**
- Create: `agent_ask.py`
- Test: `tests/test_agent_ask.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_agent_ask.py`:

```python
import unittest

from agent_ask import format_agent_steps
from rag_app.agent import AgentStep


class AgentAskTest(unittest.TestCase):
    def test_format_agent_steps_lists_react_trace(self):
        steps = [
            AgentStep(1, "Need vector context.", "retrieve_vector_context", "RAG?", "1 vector contexts"),
            AgentStep(2, "Answer.", "answer_with_evidence", "RAG?", "10 answer chars"),
        ]

        formatted = format_agent_steps(steps)

        self.assertIn("Step 1", formatted)
        self.assertIn("Thought: Need vector context.", formatted)
        self.assertIn("Action: retrieve_vector_context", formatted)
        self.assertIn("Observation: 10 answer chars", formatted)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run red test**

Run:

```bash
.venv/bin/python -m unittest tests/test_agent_ask.py -v
```

Expected: missing module.

- [ ] **Step 3: Implement CLI**

Create `agent_ask.py`:

```python
import os
import sys
from pathlib import Path
from time import perf_counter

import chromadb
from dotenv import load_dotenv

from rag_app.agent import AgentConfig, AgentStep, run_react_agent
from rag_app.agent_tools import DefaultAgentTools
from rag_app.errors import explain_openai_error
from rag_app.generation import deepseek_config
from rag_app.retrieval import retrieval_config, retrieve_contexts
from rag_app.tracing import TraceEvent, write_trace


DB_DIR = Path(".chroma")
COLLECTION_NAME = "knowledge_chunks"


def main() -> None:
    load_dotenv()
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python agent_ask.py "你的问题"')
    if not DB_DIR.exists():
        raise SystemExit("No Chroma vector database found. Run python ingest.py first.")

    question = " ".join(sys.argv[1:])
    started = perf_counter()
    try:
        generation_config = deepseek_config(os.environ)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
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
```

- [ ] **Step 4: Run green test**

Run:

```bash
.venv/bin/python -m unittest tests/test_agent_ask.py -v
```

Expected: `OK`.

---

### Task 4: Config And Docs

**Files:**
- Modify: `.env.example`
- Modify: `README.md`

- [ ] **Step 1: Update `.env.example`**

Add below `RAG_GRAPH_MAX_EVIDENCE=8`:

```text
RAG_AGENT_MAX_STEPS=4
RAG_ENABLE_AGENT_TRACE=true
```

- [ ] **Step 2: Update README**

Add to env examples:

```text
RAG_AGENT_MAX_STEPS=4
RAG_ENABLE_AGENT_TRACE=true
```

Add a section:

```markdown
## 当前 Agent/ReAct 方式

`agent_ask.py` 提供一个轻量 ReAct 风格入口：

```bash
python agent_ask.py "RAG 是什么？"
```

当前 Agent 使用确定性工具顺序，方便学习和调试：

1. `retrieve_vector_context`
2. `retrieve_graph_context`
3. `inspect_sources`
4. `answer_with_evidence`

每一步都会生成 trace，包括 thought、action、action input 和 observation。`RAG_AGENT_MAX_STEPS` 控制最多执行多少步，`RAG_ENABLE_AGENT_TRACE` 控制是否保留 trace 配置。第一版不让 LLM 自己选择工具，目的是先把工具边界和可观测性做清楚；后续可以升级成 DeepSeek JSON tool plan 或 LangGraph。
```

- [ ] **Step 3: Verify docs**

Run:

```bash
rg -n "RAG_AGENT_MAX_STEPS|RAG_ENABLE_AGENT_TRACE|agent_ask.py|当前 Agent/ReAct 方式" README.md .env.example
```

Expected: entries in both files.

---

### Task 5: Final Verification

**Files:**
- Read only unless verification reveals a bug.

- [ ] **Step 1: Focused tests**

Run:

```bash
.venv/bin/python -m unittest tests/test_agent.py tests/test_agent_tools.py tests/test_agent_ask.py -v
```

Expected: `OK`.

- [ ] **Step 2: Full tests**

Run:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Expected: `OK`.

- [ ] **Step 3: Syntax check**

Run:

```bash
.venv/bin/python -m compileall rag_app ingest.py ask.py agent_ask.py eval_retrieval.py eval_answers.py
```

Expected: no syntax errors.

---

## Self-Review Notes

- Agent orchestration is separate from tool implementations.
- Default tools are thin wrappers over existing modules.
- The first ReAct implementation is deterministic, so behavior is testable and easy to read.
- Dynamic LLM tool selection is intentionally deferred.
