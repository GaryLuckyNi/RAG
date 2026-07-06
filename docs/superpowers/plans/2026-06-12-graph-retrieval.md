# Graph Retrieval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add graph-aware retrieval on top of the existing Chroma retriever so answers can include Neo4j entity relationship evidence.

**Architecture:** Keep vector retrieval independent and add a small graph retrieval layer beside it. `graph_store.py` exposes one read method, `graph_retrieval.py` extracts seed entities and asks the graph store for related evidence, and `prompting.py` gets a separate graph evidence prompt builder so graph context stays readable and optional.

**Tech Stack:** Python, `unittest`, Neo4j Python driver, existing Chroma RAG modules.

---

## Scope

This plan implements Phase 2 only:

- Graph evidence dataclass and prompt formatting.
- Graph store read method with NullGraphStore fallback.
- Graph retrieval orchestration.
- `ask.py` integration behind `RAG_ENABLE_GRAPH`.
- README and `.env.example` updates for graph retrieval knobs.

This plan intentionally does not implement:

- ReAct Agent.
- FastAPI agent endpoints.
- Multimodal parsing.
- LLM-based entity extraction.

## File Structure

- Create `rag_app/graph_evidence.py`
  - Owns the `GraphEvidence` dataclass and formatting helpers.
- Modify `rag_app/graph_store.py`
  - Adds `query_related_evidence(normalized_names, limit)` to `GraphStore`, `NullGraphStore`, and `Neo4jGraphStore`.
- Create `rag_app/graph_retrieval.py`
  - Owns graph retrieval config, seed extraction, and graph evidence retrieval.
- Modify `rag_app/prompting.py`
  - Adds `build_graph_rag_prompt()` while keeping `build_rag_prompt()` unchanged.
- Modify `ask.py`
  - Keeps normal RAG path, but adds graph evidence when graph retrieval is enabled.
- Modify `.env.example` and `README.md`
  - Documents `RAG_GRAPH_MAX_EVIDENCE`.

---

### Task 1: Graph Evidence Formatting

**Files:**
- Create: `rag_app/graph_evidence.py`
- Test: `tests/test_graph_evidence.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_graph_evidence.py`:

```python
import unittest

from rag_app.graph_evidence import GraphEvidence, format_graph_evidence, graph_sources


class GraphEvidenceTest(unittest.TestCase):
    def test_format_graph_evidence_is_prompt_friendly(self):
        evidence = [
            GraphEvidence(
                entity="RAG",
                relation="RELATED_TO",
                related_entity="检索增强生成",
                source="example.md · RAG 入门示例 · chunk 1",
                text_preview="RAG 是检索增强生成。",
            )
        ]

        formatted = format_graph_evidence(evidence)

        self.assertIn("[G1] Entity: RAG", formatted)
        self.assertIn("Relation: RELATED_TO -> 检索增强生成", formatted)
        self.assertIn("Source: example.md · RAG 入门示例 · chunk 1", formatted)
        self.assertIn("Evidence: RAG 是检索增强生成。", formatted)

    def test_format_graph_evidence_reports_empty_context(self):
        self.assertEqual(format_graph_evidence([]), "No graph evidence was retrieved.")

    def test_graph_sources_deduplicates_in_order(self):
        evidence = [
            GraphEvidence("RAG", "RELATED_TO", "LLM", "a.md · chunk 1", "a"),
            GraphEvidence("RAG", "RELATED_TO", "知识库", "a.md · chunk 1", "b"),
            GraphEvidence("LLM", "RELATED_TO", "知识库", "b.md · chunk 1", "c"),
        ]

        self.assertEqual(graph_sources(evidence), ["a.md · chunk 1", "b.md · chunk 1"])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run red test**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_evidence.py -v
```

Expected:

```text
ModuleNotFoundError: No module named 'rag_app.graph_evidence'
```

- [ ] **Step 3: Implement minimal module**

Create `rag_app/graph_evidence.py`:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class GraphEvidence:
    entity: str
    relation: str
    related_entity: str
    source: str
    text_preview: str


def format_graph_evidence(evidence: list[GraphEvidence]) -> str:
    if not evidence:
        return "No graph evidence was retrieved."
    blocks = []
    for index, item in enumerate(evidence, start=1):
        blocks.append(
            f"[G{index}] Entity: {item.entity}\n"
            f"Relation: {item.relation} -> {item.related_entity}\n"
            f"Source: {item.source}\n"
            f"Evidence: {item.text_preview}"
        )
    return "\n\n".join(blocks)


def graph_sources(evidence: list[GraphEvidence]) -> list[str]:
    sources = []
    seen = set()
    for item in evidence:
        if item.source in seen:
            continue
        seen.add(item.source)
        sources.append(item.source)
    return sources
```

- [ ] **Step 4: Run green test**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_evidence.py -v
```

Expected:

```text
Ran 3 tests
OK
```

---

### Task 2: Graph Store Read Method

**Files:**
- Modify: `rag_app/graph_store.py`
- Modify: `tests/test_graph_store.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_graph_store.py`:

```python
    def test_null_store_returns_no_related_evidence(self):
        store = NullGraphStore()

        self.assertEqual(store.query_related_evidence(["rag"], limit=5), [])
```

Add to `Neo4jGraphStoreTest`:

```python
    def test_neo4j_store_queries_related_evidence(self):
        from rag_app.graph_store import Neo4jGraphStore

        fake_driver = FakeDriver()
        fake_driver.session_instance.rows = [
            {
                "entity": "RAG",
                "relation": "RELATED_TO",
                "related_entity": "检索增强生成",
                "source": "example.md · RAG 入门示例 · chunk 1",
                "text_preview": "RAG 是检索增强生成。",
            }
        ]
        store = Neo4jGraphStore(
            GraphConfig(True, "bolt://localhost:7687", "neo4j", "secret", "rag"),
            driver=fake_driver,
        )

        rows = store.query_related_evidence(["rag"], limit=3)

        self.assertEqual(rows, fake_driver.session_instance.rows)
        query, parameters = fake_driver.session_instance.queries[-1]
        self.assertIn("MATCH (seed:Entity)", query)
        self.assertIn("RELATED_TO", query)
        self.assertEqual(parameters, {"normalized_names": ["rag"], "limit": 3})
```

Change `FakeSession.run()` in `tests/test_graph_store.py` to return `self.rows`:

```python
    def __init__(self):
        self.queries = []
        self.rows = []

    def run(self, query, parameters=None):
        self.queries.append((query, parameters or {}))
        return self.rows
```

- [ ] **Step 2: Run red test**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_store.py -v
```

Expected:

```text
AttributeError: 'NullGraphStore' object has no attribute 'query_related_evidence'
```

- [ ] **Step 3: Implement graph store read method**

Add `query_related_evidence()` to `NullGraphStore`:

```python
    def query_related_evidence(self, normalized_names: list[str], limit: int) -> list[dict[str, object]]:
        return []
```

Add it to `GraphStore` Protocol:

```python
    def query_related_evidence(self, normalized_names: list[str], limit: int) -> list[dict[str, object]]:
        ...
```

Add to `Neo4jGraphStore`:

```python
    def query_related_evidence(self, normalized_names: list[str], limit: int) -> list[dict[str, object]]:
        if not normalized_names or limit <= 0:
            return []
        with self.driver.session(database=self.config.database) as session:
            rows = session.run(
                """
                MATCH (seed:Entity)
                WHERE seed.normalized_name IN $normalized_names
                MATCH (seed)-[relation:RELATED_TO]-(related:Entity)
                MATCH (related)<-[:MENTIONS]-(chunk:Chunk)
                RETURN seed.name AS entity,
                       type(relation) AS relation,
                       related.name AS related_entity,
                       chunk.citation AS source,
                       chunk.text_preview AS text_preview
                ORDER BY source, related_entity
                LIMIT $limit
                """,
                {"normalized_names": normalized_names, "limit": limit},
            )
            return [dict(row) for row in rows]
```

- [ ] **Step 4: Run green test**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_store.py -v
```

Expected:

```text
OK
```

---

### Task 3: Graph Retrieval Orchestration

**Files:**
- Create: `rag_app/graph_retrieval.py`
- Test: `tests/test_graph_retrieval.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_graph_retrieval.py`:

```python
import unittest

from rag_app.graph_retrieval import graph_retrieval_config, retrieve_graph_evidence, seed_entities


class FakeGraphStore:
    def __init__(self):
        self.calls = []

    def query_related_evidence(self, normalized_names, limit):
        self.calls.append((normalized_names, limit))
        return [
            {
                "entity": "RAG",
                "relation": "RELATED_TO",
                "related_entity": "检索增强生成",
                "source": "example.md · RAG 入门示例 · chunk 1",
                "text_preview": "RAG 是检索增强生成。",
            }
        ]


class GraphRetrievalTest(unittest.TestCase):
    def test_graph_retrieval_config_defaults(self):
        config = graph_retrieval_config({})

        self.assertFalse(config.enabled)
        self.assertEqual(config.max_evidence, 8)

    def test_seed_entities_uses_question_and_contexts(self):
        contexts = [{"text": "# 知识库\nRAG 使用知识库。"}]

        seeds = seed_entities("RAG 是什么？", contexts)

        self.assertIn("rag", seeds)
        self.assertIn("知识库", seeds)

    def test_retrieve_graph_evidence_returns_empty_when_disabled(self):
        store = FakeGraphStore()

        evidence = retrieve_graph_evidence("RAG 是什么？", [], store, {})

        self.assertEqual(evidence, [])
        self.assertEqual(store.calls, [])

    def test_retrieve_graph_evidence_queries_store_and_converts_rows(self):
        store = FakeGraphStore()

        evidence = retrieve_graph_evidence(
            "RAG 是什么？",
            [{"text": "# RAG 入门示例\nRAG 是检索增强生成。"}],
            store,
            {"RAG_ENABLE_GRAPH": "true", "RAG_GRAPH_MAX_EVIDENCE": "3"},
        )

        self.assertEqual(store.calls[0][1], 3)
        self.assertEqual(evidence[0].entity, "RAG")
        self.assertEqual(evidence[0].relation, "RELATED_TO")
        self.assertEqual(evidence[0].related_entity, "检索增强生成")
        self.assertEqual(evidence[0].source, "example.md · RAG 入门示例 · chunk 1")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run red test**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_retrieval.py -v
```

Expected:

```text
ModuleNotFoundError: No module named 'rag_app.graph_retrieval'
```

- [ ] **Step 3: Implement graph retrieval module**

Create `rag_app/graph_retrieval.py`:

```python
from dataclasses import dataclass

from rag_app.entity_extraction import extract_entities
from rag_app.graph_evidence import GraphEvidence
from rag_app.graph_store import GraphStore, graph_config


@dataclass(frozen=True)
class GraphRetrievalConfig:
    enabled: bool
    max_evidence: int


def graph_retrieval_config(environ: dict[str, str]) -> GraphRetrievalConfig:
    return GraphRetrievalConfig(
        enabled=graph_config(environ).enabled,
        max_evidence=int(environ.get("RAG_GRAPH_MAX_EVIDENCE", "8")),
    )


def seed_entities(question: str, contexts: list[dict[str, str]]) -> list[str]:
    text_parts = [question]
    text_parts.extend(context.get("text", "") for context in contexts)
    seen = set()
    seeds = []
    for entity in extract_entities("\n".join(text_parts)):
        if entity.normalized_name in seen:
            continue
        seen.add(entity.normalized_name)
        seeds.append(entity.normalized_name)
    return seeds


def retrieve_graph_evidence(
    question: str,
    vector_contexts: list[dict[str, str]],
    graph_store: GraphStore,
    environ: dict[str, str],
) -> list[GraphEvidence]:
    config = graph_retrieval_config(environ)
    if not config.enabled:
        return []
    seeds = seed_entities(question, vector_contexts)
    if not seeds:
        return []
    rows = graph_store.query_related_evidence(seeds, limit=config.max_evidence)
    return [_graph_evidence_from_row(row) for row in rows]


def _graph_evidence_from_row(row: dict[str, object]) -> GraphEvidence:
    return GraphEvidence(
        entity=str(row.get("entity", "")),
        relation=str(row.get("relation", "")),
        related_entity=str(row.get("related_entity", "")),
        source=str(row.get("source", "")),
        text_preview=str(row.get("text_preview", "")),
    )
```

- [ ] **Step 4: Run green test**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_retrieval.py -v
```

Expected:

```text
Ran 4 tests
OK
```

---

### Task 4: Graph Prompt Builder

**Files:**
- Modify: `rag_app/prompting.py`
- Modify: `tests/test_prompting.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_prompting.py`:

```python
    def test_build_graph_rag_prompt_contains_vector_and_graph_evidence(self):
        from rag_app.graph_evidence import GraphEvidence
        from rag_app.prompting import build_graph_rag_prompt

        prompt = build_graph_rag_prompt(
            "RAG 是什么？",
            [{"source": "example.md · chunk 1", "text": "RAG 是检索增强生成。"}],
            [
                GraphEvidence(
                    entity="RAG",
                    relation="RELATED_TO",
                    related_entity="知识库",
                    source="example.md · chunk 1",
                    text_preview="RAG 使用知识库。",
                )
            ],
        )

        self.assertIn("Vector Evidence:", prompt)
        self.assertIn("Graph Evidence:", prompt)
        self.assertIn("[G1] Entity: RAG", prompt)
        self.assertIn("Question: RAG 是什么？", prompt)
```

- [ ] **Step 2: Run red test**

Run:

```bash
.venv/bin/python -m unittest tests/test_prompting.py -v
```

Expected:

```text
ImportError: cannot import name 'build_graph_rag_prompt'
```

- [ ] **Step 3: Implement prompt builder**

Modify `rag_app/prompting.py`:

```python
from rag_app.graph_evidence import GraphEvidence, format_graph_evidence
```

Add:

```python
def build_graph_rag_prompt(
    question: str,
    contexts: list[dict[str, str]],
    graph_evidence: list[GraphEvidence],
) -> str:
    vector_blocks = []
    for index, context in enumerate(contexts, start=1):
        source = context.get("source", "unknown source")
        text = context.get("text", "")
        vector_blocks.append(f"[{index}] Source: {source}\n{text}")
    vector_context = "\n\n".join(vector_blocks) or "No vector evidence was retrieved."
    graph_context = format_graph_evidence(graph_evidence)
    return (
        "You are a careful GraphRAG assistant. Answer the user's question using only "
        "the vector and graph evidence below. If the evidence is not enough, say you do not know.\n\n"
        f"Vector Evidence:\n{vector_context}\n\n"
        f"Graph Evidence:\n{graph_context}\n\n"
        f"Question: {question}\n\n"
        "Answer in Chinese. Include a short 'Sources' section listing the source names you used. "
        "If graph evidence is only based on entity co-occurrence, treat it as supporting context, not as a guaranteed fact."
    )
```

- [ ] **Step 4: Run green test**

Run:

```bash
.venv/bin/python -m unittest tests/test_prompting.py -v
```

Expected:

```text
OK
```

---

### Task 5: CLI Integration

**Files:**
- Modify: `ask.py`
- Test: `tests/test_graph_retrieval.py`
- Modify: `.env.example`
- Modify: `README.md`

- [ ] **Step 1: Add integration test around graph retrieval config**

Add to `tests/test_graph_retrieval.py`:

```python
    def test_graph_retrieval_config_reads_max_evidence(self):
        config = graph_retrieval_config(
            {
                "RAG_ENABLE_GRAPH": "true",
                "NEO4J_URI": "bolt://localhost:7687",
                "NEO4J_USER": "neo4j",
                "NEO4J_PASSWORD": "secret",
                "RAG_GRAPH_MAX_EVIDENCE": "2",
            }
        )

        self.assertTrue(config.enabled)
        self.assertEqual(config.max_evidence, 2)
```

- [ ] **Step 2: Run red or existing test**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_retrieval.py -v
```

Expected:

```text
OK
```

This may pass if Task 3 already implemented the config. If it passes immediately, proceed because the CLI wiring is the behavior change.

- [ ] **Step 3: Wire `ask.py`**

Modify imports:

```python
from rag_app.generation import deepseek_config, generate_answer
from rag_app.graph_evidence import graph_sources
from rag_app.graph_retrieval import retrieve_graph_evidence
from rag_app.graph_store import graph_store_from_env
from rag_app.prompting import build_graph_rag_prompt, build_rag_prompt, unique_sources
```

After vector `contexts = retrieve_contexts(...)`, add:

```python
    graph_store = graph_store_from_env(os.environ)
    graph_evidence = retrieve_graph_evidence(question, contexts, graph_store, os.environ)
```

Replace prompt building with:

```python
    if graph_evidence:
        prompt = build_graph_rag_prompt(question, contexts, graph_evidence)
    else:
        prompt = build_rag_prompt(question, contexts)
```

Add graph sources to printed verified sources:

```python
    sources = unique_sources(contexts)
    for source in graph_sources(graph_evidence):
        if source not in sources:
            sources.append(source)
```

Add trace metadata:

```python
                "graph_evidence_count": len(graph_evidence),
```

Close graph store in a `finally` block if this becomes necessary. If the store only opens a Neo4j driver, call `graph_store.close()` after retrieval to avoid leaking the driver.

- [ ] **Step 4: Update env/docs**

Add to `.env.example` below `NEO4J_DATABASE=neo4j`:

```text
RAG_GRAPH_MAX_EVIDENCE=8
```

Add the same line to README env examples and graph section. Explain that this limits graph evidence sent to the model.

- [ ] **Step 5: Run tests**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_retrieval.py tests/test_prompting.py -v
```

Expected:

```text
OK
```

---

### Task 6: Final Verification

**Files:**
- Read only unless verification reveals a bug.

- [ ] **Step 1: Focused tests**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_evidence.py tests/test_graph_store.py tests/test_graph_retrieval.py tests/test_prompting.py -v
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
.venv/bin/python -m compileall rag_app ingest.py ask.py eval_retrieval.py eval_answers.py
```

Expected: no syntax errors.

- [ ] **Step 4: Chroma-only ask path remains available**

Run without making network calls:

```bash
RAG_ENABLE_GRAPH=false .venv/bin/python -m unittest tests/test_generation.py tests/test_prompting.py -v
```

Expected: `OK`.

---

## Self-Review Notes

- Scope stays modular: graph evidence, store read, retrieval orchestration, prompting, and CLI wiring are separate.
- Agent/ReAct and multimodal are intentionally deferred.
- Graph retrieval is optional and disabled unless Neo4j is configured through existing graph config.
- The plan keeps `build_rag_prompt()` intact so current RAG callers do not have to change.
