# GraphRAG Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the first production-shaped GraphRAG layer: Neo4j configuration, deterministic entity/relation extraction, a graph store boundary, and ingestion integration with graceful fallback.

**Architecture:** Keep Chroma as the primary vector index and add Neo4j as an optional graph index. `ingest.py` writes vector chunks as before, then writes graph records only when graph mode is enabled and configured. Retrieval, Agent/ReAct, and multimodal support will be implemented in later plans after this foundation is stable.

**Tech Stack:** Python, `unittest`, Chroma, Neo4j Python driver, DeepSeek-compatible OpenAI client, dotenv.

---

## Scope

This plan implements Phase 1 only:

- `rag_app/graph_store.py`
- `rag_app/entity_extraction.py`
- `ingest.py` graph indexing hook
- `.env.example`, `requirements.txt`, and `README.md` updates
- Unit tests and fake graph-store integration tests

This plan intentionally does not implement:

- ReAct Agent
- `/api/agent/chat`
- graph-aware answer prompting
- image/PDF multimodal ingestion

Those features get their own plans after this one passes.

## File Structure

- Create `rag_app/entity_extraction.py`
  - Defines `Entity`, `Relation`, `GraphChunkRecord`, `extract_entities()`, `build_relations()`, and `graph_record_for_chunk()`.
- Create `rag_app/graph_store.py`
  - Defines `GraphConfig`, `GraphStore`, `NullGraphStore`, `Neo4jGraphStore`, and `graph_store_from_env()`.
- Modify `ingest.py`
  - Builds graph records during chunk processing.
  - Opens graph store after Chroma setup.
  - Writes graph records for changed documents only.
  - Skips graph indexing when disabled or unconfigured.
- Modify `requirements.txt`
  - Adds `neo4j>=5.20.0`.
- Modify `.env.example`
  - Adds graph configuration with placeholder password.
- Modify `README.md`
  - Documents how graph indexing works and how to enable Neo4j.
- Create `tests/test_entity_extraction.py`
  - Covers deterministic extraction and relations.
- Create `tests/test_graph_store.py`
  - Covers config parsing and disabled fallback.
- Modify `tests/test_ingest.py`
  - Covers ingestion graph-record construction through a fake graph store.

---

### Task 1: Add Deterministic Entity Extraction

**Files:**
- Create: `rag_app/entity_extraction.py`
- Test: `tests/test_entity_extraction.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_entity_extraction.py`:

```python
import unittest

from rag_app.entity_extraction import (
    Entity,
    build_relations,
    extract_entities,
    graph_record_for_chunk,
    normalize_entity_name,
)


class EntityExtractionTest(unittest.TestCase):
    def test_normalize_entity_name_strips_and_lowercases_ascii(self):
        self.assertEqual(normalize_entity_name("  RAG  "), "rag")
        self.assertEqual(normalize_entity_name(" 检索增强生成 "), "检索增强生成")

    def test_extract_entities_finds_markdown_headings_acronyms_and_chinese_terms(self):
        text = "# RAG 入门示例\nRAG 也叫检索增强生成。LLM 可以结合知识库回答问题。"

        entities = extract_entities(text)
        names = [entity.name for entity in entities]

        self.assertIn("RAG 入门示例", names)
        self.assertIn("RAG", names)
        self.assertIn("LLM", names)
        self.assertIn("检索增强生成", names)
        self.assertEqual(len(names), len(set(names)))

    def test_build_relations_creates_sorted_unique_related_to_edges(self):
        entities = [
            Entity(name="RAG", normalized_name="rag", entity_type="acronym"),
            Entity(name="LLM", normalized_name="llm", entity_type="acronym"),
            Entity(name="检索增强生成", normalized_name="检索增强生成", entity_type="term"),
        ]

        relations = build_relations(entities)
        pairs = {(relation.source, relation.target) for relation in relations}

        self.assertEqual(
            pairs,
            {
                ("llm", "rag"),
                ("rag", "检索增强生成"),
                ("llm", "检索增强生成"),
            },
        )

    def test_graph_record_for_chunk_contains_entities_relations_and_chunk_metadata(self):
        record = graph_record_for_chunk(
            chunk_id="knowledge/example.md#1",
            source_path="knowledge/example.md",
            citation="example.md · RAG 入门示例 · chunk 1",
            text="# RAG 入门示例\nRAG 是检索增强生成。",
        )

        self.assertEqual(record.chunk_id, "knowledge/example.md#1")
        self.assertEqual(record.source_path, "knowledge/example.md")
        self.assertEqual(record.citation, "example.md · RAG 入门示例 · chunk 1")
        self.assertLessEqual(len(record.text_preview), 240)
        self.assertTrue(record.entities)
        self.assertTrue(record.relations)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
.venv/bin/python -m unittest tests/test_entity_extraction.py -v
```

Expected:

```text
ModuleNotFoundError: No module named 'rag_app.entity_extraction'
```

- [ ] **Step 3: Implement entity extraction**

Create `rag_app/entity_extraction.py`:

```python
import re
from dataclasses import dataclass
from itertools import combinations


ACRONYM_PATTERN = re.compile(r"\b[A-Z][A-Z0-9]{1,9}\b")
HEADING_PATTERN = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", re.MULTILINE)
CHINESE_TERM_PATTERN = re.compile(r"[\u4e00-\u9fff]{2,12}(?:生成|检索|模型|知识库|向量|图谱|实体|关系|索引|召回|重排)")


@dataclass(frozen=True)
class Entity:
    name: str
    normalized_name: str
    entity_type: str


@dataclass(frozen=True)
class Relation:
    source: str
    target: str
    relation_type: str


@dataclass(frozen=True)
class GraphChunkRecord:
    chunk_id: str
    source_path: str
    citation: str
    text_preview: str
    entities: list[Entity]
    relations: list[Relation]


def normalize_entity_name(name: str) -> str:
    stripped = " ".join(name.strip().split())
    if stripped.isascii():
        return stripped.lower()
    return stripped


def extract_entities(text: str) -> list[Entity]:
    candidates: list[Entity] = []
    for heading in HEADING_PATTERN.findall(text):
        _append_entity(candidates, heading, "heading")
    for acronym in ACRONYM_PATTERN.findall(text):
        _append_entity(candidates, acronym, "acronym")
    for term in CHINESE_TERM_PATTERN.findall(text):
        _append_entity(candidates, term, "term")
    return candidates


def build_relations(entities: list[Entity]) -> list[Relation]:
    normalized_names = sorted({entity.normalized_name for entity in entities})
    return [
        Relation(source=source, target=target, relation_type="RELATED_TO")
        for source, target in combinations(normalized_names, 2)
    ]


def graph_record_for_chunk(
    chunk_id: str,
    source_path: str,
    citation: str,
    text: str,
) -> GraphChunkRecord:
    entities = extract_entities(text)
    return GraphChunkRecord(
        chunk_id=chunk_id,
        source_path=source_path,
        citation=citation,
        text_preview=text[:240],
        entities=entities,
        relations=build_relations(entities),
    )


def _append_entity(entities: list[Entity], name: str, entity_type: str) -> None:
    normalized_name = normalize_entity_name(name)
    if not normalized_name:
        return
    if any(entity.normalized_name == normalized_name for entity in entities):
        return
    entities.append(Entity(name=" ".join(name.strip().split()), normalized_name=normalized_name, entity_type=entity_type))
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
.venv/bin/python -m unittest tests/test_entity_extraction.py -v
```

Expected:

```text
Ran 4 tests
OK
```

- [ ] **Step 5: Commit**

Run:

```bash
git add rag_app/entity_extraction.py tests/test_entity_extraction.py
git commit -m "feat: add deterministic entity extraction"
```

---

### Task 2: Add Graph Store Configuration And Null Store

**Files:**
- Create: `rag_app/graph_store.py`
- Test: `tests/test_graph_store.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_graph_store.py`:

```python
import unittest

from rag_app.graph_store import GraphConfig, NullGraphStore, graph_config, graph_store_from_env


class GraphStoreTest(unittest.TestCase):
    def test_graph_config_defaults_to_disabled(self):
        config = graph_config({})

        self.assertFalse(config.enabled)
        self.assertIsNone(config.uri)
        self.assertEqual(config.database, "neo4j")

    def test_graph_config_enables_only_with_required_credentials(self):
        config = graph_config(
            {
                "RAG_ENABLE_GRAPH": "true",
                "NEO4J_URI": "bolt://localhost:7687",
                "NEO4J_USER": "neo4j",
                "NEO4J_PASSWORD": "secret",
                "NEO4J_DATABASE": "rag",
            }
        )

        self.assertTrue(config.enabled)
        self.assertEqual(config.uri, "bolt://localhost:7687")
        self.assertEqual(config.user, "neo4j")
        self.assertEqual(config.password, "secret")
        self.assertEqual(config.database, "rag")

    def test_graph_config_disables_when_credentials_are_missing(self):
        config = graph_config({"RAG_ENABLE_GRAPH": "true", "NEO4J_URI": "bolt://localhost:7687"})

        self.assertFalse(config.enabled)

    def test_graph_store_from_env_returns_null_store_when_disabled(self):
        store = graph_store_from_env({})

        self.assertIsInstance(store, NullGraphStore)

    def test_null_store_accepts_indexing_calls(self):
        store = NullGraphStore()

        store.setup()
        store.delete_source("knowledge/example.md")
        store.upsert_document(
            source_path="knowledge/example.md",
            source_name="example.md",
            title="RAG 入门示例",
            doc_type="knowledge",
            visibility="public",
        )
        store.upsert_chunk(
            chunk_id="knowledge/example.md#1",
            source_path="knowledge/example.md",
            chunk_index=1,
            citation="example.md · RAG 入门示例 · chunk 1",
            text_preview="RAG 是检索增强生成。",
        )
        store.upsert_entity(name="RAG", normalized_name="rag", entity_type="acronym")
        store.link_chunk_entity("knowledge/example.md#1", "rag")
        store.upsert_entity_relation("rag", "llm", "RELATED_TO")
        store.close()


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_store.py -v
```

Expected:

```text
ModuleNotFoundError: No module named 'rag_app.graph_store'
```

- [ ] **Step 3: Implement graph config and null store**

Create `rag_app/graph_store.py`:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class GraphConfig:
    enabled: bool
    uri: str | None
    user: str | None
    password: str | None
    database: str


class NullGraphStore:
    def setup(self) -> None:
        return None

    def delete_source(self, source_path: str) -> None:
        return None

    def upsert_document(
        self,
        source_path: str,
        source_name: str,
        title: str,
        doc_type: str,
        visibility: str,
    ) -> None:
        return None

    def upsert_chunk(
        self,
        chunk_id: str,
        source_path: str,
        chunk_index: int,
        citation: str,
        text_preview: str,
    ) -> None:
        return None

    def upsert_entity(self, name: str, normalized_name: str, entity_type: str) -> None:
        return None

    def link_chunk_entity(self, chunk_id: str, normalized_name: str) -> None:
        return None

    def upsert_entity_relation(self, source: str, target: str, relation_type: str) -> None:
        return None

    def close(self) -> None:
        return None


def graph_config(environ: dict[str, str]) -> GraphConfig:
    requested = _enabled(environ.get("RAG_ENABLE_GRAPH", ""))
    uri = environ.get("NEO4J_URI") or None
    user = environ.get("NEO4J_USER") or None
    password = environ.get("NEO4J_PASSWORD") or None
    enabled = requested and bool(uri and user and password)
    return GraphConfig(
        enabled=enabled,
        uri=uri,
        user=user,
        password=password,
        database=environ.get("NEO4J_DATABASE", "neo4j"),
    )


def graph_store_from_env(environ: dict[str, str]):
    config = graph_config(environ)
    if not config.enabled:
        return NullGraphStore()
    return Neo4jGraphStore(config)


def _enabled(value: str) -> bool:
    return value.lower() in {"1", "true", "yes"}


class Neo4jGraphStore:
    def __init__(self, config: GraphConfig):
        raise RuntimeError("Neo4jGraphStore is implemented in the next task.")
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_store.py -v
```

Expected:

```text
Ran 5 tests
OK
```

- [ ] **Step 5: Commit**

Run:

```bash
git add rag_app/graph_store.py tests/test_graph_store.py
git commit -m "feat: add graph store configuration"
```

---

### Task 3: Implement Neo4j Graph Store

**Files:**
- Modify: `rag_app/graph_store.py`
- Modify: `requirements.txt`
- Modify: `tests/test_graph_store.py`

- [ ] **Step 1: Extend tests with a fake Neo4j driver**

Append to `tests/test_graph_store.py`:

```python

class FakeSession:
    def __init__(self):
        self.queries = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def run(self, query, parameters=None):
        self.queries.append((query, parameters or {}))


class FakeDriver:
    def __init__(self):
        self.session_instance = FakeSession()
        self.closed = False

    def session(self, database=None):
        self.database = database
        return self.session_instance

    def close(self):
        self.closed = True


class Neo4jGraphStoreTest(unittest.TestCase):
    def test_neo4j_store_writes_constraints_and_records(self):
        from rag_app.graph_store import Neo4jGraphStore

        fake_driver = FakeDriver()
        config = GraphConfig(
            enabled=True,
            uri="bolt://localhost:7687",
            user="neo4j",
            password="secret",
            database="rag",
        )
        store = Neo4jGraphStore(config, driver=fake_driver)

        store.setup()
        store.delete_source("knowledge/example.md")
        store.upsert_document(
            source_path="knowledge/example.md",
            source_name="example.md",
            title="RAG 入门示例",
            doc_type="knowledge",
            visibility="public",
        )
        store.upsert_chunk(
            chunk_id="knowledge/example.md#1",
            source_path="knowledge/example.md",
            chunk_index=1,
            citation="example.md · RAG 入门示例 · chunk 1",
            text_preview="RAG 是检索增强生成。",
        )
        store.upsert_entity("RAG", "rag", "acronym")
        store.link_chunk_entity("knowledge/example.md#1", "rag")
        store.upsert_entity_relation("rag", "llm", "RELATED_TO")
        store.close()

        queries = [query for query, _ in fake_driver.session_instance.queries]
        self.assertTrue(any("CREATE CONSTRAINT document_source_path" in query for query in queries))
        self.assertTrue(any("MERGE (document:Document" in query for query in queries))
        self.assertTrue(any("MERGE (chunk:Chunk" in query for query in queries))
        self.assertTrue(any("MERGE (entity:Entity" in query for query in queries))
        self.assertTrue(any("MERGE (chunk)-[:MENTIONS]->(entity)" in query for query in queries))
        self.assertTrue(any("MERGE (source)-[relation:RELATED_TO]->(target)" in query for query in queries))
        self.assertTrue(fake_driver.closed)
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_store.py -v
```

Expected:

```text
TypeError: Neo4jGraphStore.__init__() got an unexpected keyword argument 'driver'
```

- [ ] **Step 3: Add Neo4j dependency**

Modify `requirements.txt`:

```text
openai>=2.0.0
python-dotenv>=1.0.0
sentence-transformers>=5.0.0
chromadb>=1.0.0
fastapi>=0.115.0
uvicorn>=0.30.0
python-multipart>=0.0.9
cryptography>=42.0.0
neo4j>=5.20.0
```

- [ ] **Step 4: Implement Neo4jGraphStore**

Replace the `Neo4jGraphStore` class in `rag_app/graph_store.py` with:

```python
class Neo4jGraphStore:
    def __init__(self, config: GraphConfig, driver=None):
        self.config = config
        self.driver = driver or _neo4j_driver(config)

    def setup(self) -> None:
        statements = [
            "CREATE CONSTRAINT document_source_path IF NOT EXISTS FOR (document:Document) REQUIRE document.source_path IS UNIQUE",
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (chunk:Chunk) REQUIRE chunk.chunk_id IS UNIQUE",
            "CREATE CONSTRAINT entity_normalized_name IF NOT EXISTS FOR (entity:Entity) REQUIRE entity.normalized_name IS UNIQUE",
        ]
        with self.driver.session(database=self.config.database) as session:
            for statement in statements:
                session.run(statement)

    def delete_source(self, source_path: str) -> None:
        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                MATCH (document:Document {source_path: $source_path})
                OPTIONAL MATCH (document)-[:HAS_CHUNK]->(chunk:Chunk)
                DETACH DELETE document, chunk
                """,
                {"source_path": source_path},
            )

    def upsert_document(
        self,
        source_path: str,
        source_name: str,
        title: str,
        doc_type: str,
        visibility: str,
    ) -> None:
        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                MERGE (document:Document {source_path: $source_path})
                SET document.source_name = $source_name,
                    document.title = $title,
                    document.doc_type = $doc_type,
                    document.visibility = $visibility
                """,
                {
                    "source_path": source_path,
                    "source_name": source_name,
                    "title": title,
                    "doc_type": doc_type,
                    "visibility": visibility,
                },
            )

    def upsert_chunk(
        self,
        chunk_id: str,
        source_path: str,
        chunk_index: int,
        citation: str,
        text_preview: str,
    ) -> None:
        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                MATCH (document:Document {source_path: $source_path})
                MERGE (chunk:Chunk {chunk_id: $chunk_id})
                SET chunk.source_path = $source_path,
                    chunk.chunk_index = $chunk_index,
                    chunk.citation = $citation,
                    chunk.text_preview = $text_preview
                MERGE (document)-[:HAS_CHUNK]->(chunk)
                """,
                {
                    "chunk_id": chunk_id,
                    "source_path": source_path,
                    "chunk_index": chunk_index,
                    "citation": citation,
                    "text_preview": text_preview,
                },
            )

    def upsert_entity(self, name: str, normalized_name: str, entity_type: str) -> None:
        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                MERGE (entity:Entity {normalized_name: $normalized_name})
                SET entity.name = $name,
                    entity.entity_type = $entity_type
                """,
                {"name": name, "normalized_name": normalized_name, "entity_type": entity_type},
            )

    def link_chunk_entity(self, chunk_id: str, normalized_name: str) -> None:
        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                MATCH (chunk:Chunk {chunk_id: $chunk_id})
                MATCH (entity:Entity {normalized_name: $normalized_name})
                MERGE (chunk)-[:MENTIONS]->(entity)
                MERGE (entity)-[:MENTIONED_IN]->(chunk)
                """,
                {"chunk_id": chunk_id, "normalized_name": normalized_name},
            )

    def upsert_entity_relation(self, source: str, target: str, relation_type: str) -> None:
        if relation_type != "RELATED_TO":
            raise ValueError(f"Unsupported relation type: {relation_type}")
        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                MATCH (source:Entity {normalized_name: $source})
                MATCH (target:Entity {normalized_name: $target})
                MERGE (source)-[relation:RELATED_TO]->(target)
                """,
                {"source": source, "target": target},
            )

    def close(self) -> None:
        self.driver.close()
```

Add this helper below `_enabled()`:

```python
def _neo4j_driver(config: GraphConfig):
    from neo4j import GraphDatabase

    return GraphDatabase.driver(config.uri, auth=(config.user, config.password))
```

- [ ] **Step 5: Run tests**

Run:

```bash
.venv/bin/python -m unittest tests/test_graph_store.py -v
```

Expected:

```text
Ran 6 tests
OK
```

- [ ] **Step 6: Commit**

Run:

```bash
git add requirements.txt rag_app/graph_store.py tests/test_graph_store.py
git commit -m "feat: add neo4j graph store"
```

---

### Task 4: Integrate Graph Records Into Ingestion

**Files:**
- Modify: `ingest.py`
- Modify: `tests/test_ingest.py`

- [ ] **Step 1: Add failing ingest tests**

Append to `tests/test_ingest.py`:

```python

class FakeGraphStore:
    def __init__(self):
        self.calls = []

    def setup(self):
        self.calls.append(("setup",))

    def delete_source(self, source_path):
        self.calls.append(("delete_source", source_path))

    def upsert_document(self, source_path, source_name, title, doc_type, visibility):
        self.calls.append(("upsert_document", source_path, source_name, title, doc_type, visibility))

    def upsert_chunk(self, chunk_id, source_path, chunk_index, citation, text_preview):
        self.calls.append(("upsert_chunk", chunk_id, source_path, chunk_index, citation, text_preview))

    def upsert_entity(self, name, normalized_name, entity_type):
        self.calls.append(("upsert_entity", name, normalized_name, entity_type))

    def link_chunk_entity(self, chunk_id, normalized_name):
        self.calls.append(("link_chunk_entity", chunk_id, normalized_name))

    def upsert_entity_relation(self, source, target, relation_type):
        self.calls.append(("upsert_entity_relation", source, target, relation_type))

    def close(self):
        self.calls.append(("close",))


class GraphIngestTest(unittest.TestCase):
    def test_index_graph_records_writes_documents_chunks_entities_and_relations(self):
        from ingest import index_graph_records
        from rag_app.entity_extraction import graph_record_for_chunk
        from rag_app.metadata import build_chunk_metadata

        graph_store = FakeGraphStore()
        source_path = Path("knowledge/example.md")
        metadata = build_chunk_metadata(source_path, "# RAG 入门示例\nRAG 是检索增强生成。", 1)
        graph_record = graph_record_for_chunk(
            chunk_id="knowledge/example.md#1",
            source_path="knowledge/example.md",
            citation=metadata["citation"],
            text="# RAG 入门示例\nRAG 是检索增强生成。",
        )

        index_graph_records(
            graph_store=graph_store,
            changed_source_paths=["knowledge/example.md"],
            removed_source_paths=["knowledge/old.md"],
            graph_records_by_source={"knowledge/example.md": [graph_record]},
            metadata_by_source={"knowledge/example.md": metadata},
        )

        call_names = [call[0] for call in graph_store.calls]
        self.assertIn("setup", call_names)
        self.assertIn(("delete_source", "knowledge/old.md"), graph_store.calls)
        self.assertIn(("delete_source", "knowledge/example.md"), graph_store.calls)
        self.assertTrue(any(call[0] == "upsert_document" for call in graph_store.calls))
        self.assertTrue(any(call[0] == "upsert_chunk" for call in graph_store.calls))
        self.assertTrue(any(call[0] == "upsert_entity" for call in graph_store.calls))
        self.assertTrue(any(call[0] == "link_chunk_entity" for call in graph_store.calls))
        self.assertTrue(any(call[0] == "upsert_entity_relation" for call in graph_store.calls))
        self.assertEqual(graph_store.calls[-1], ("close",))
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
.venv/bin/python -m unittest tests/test_ingest.py -v
```

Expected:

```text
ImportError: cannot import name 'index_graph_records' from 'ingest'
```

- [ ] **Step 3: Modify ingestion imports**

Add to the top of `ingest.py`:

```python
import os
```

Add imports:

```python
from rag_app.entity_extraction import graph_record_for_chunk
from rag_app.graph_store import graph_store_from_env
```

- [ ] **Step 4: Build graph records during chunk creation**

Inside the chunk loop in `main()`, after `metadata = build_chunk_metadata(...)`, use one shared `chunk_id`:

```python
chunk_id = f"{document.source.as_posix()}#{index}"
metadata = build_chunk_metadata(document.source, document.text, index)
```

Change the chunk append object to use `chunk_id`:

```python
chunks_by_source[source_path].append(
    {
        "id": chunk_id,
        "text": chunk,
        "metadata": metadata,
    }
)
```

Before the loop over documents, add:

```python
graph_records_by_source = {}
metadata_by_source = {}
```

Inside the loop for each source, initialize:

```python
graph_records_by_source[source_path] = []
```

Inside the chunk loop, after appending to `chunks_by_source`, add:

```python
metadata_by_source[source_path] = metadata
graph_records_by_source[source_path].append(
    graph_record_for_chunk(
        chunk_id=chunk_id,
        source_path=source_path,
        citation=metadata["citation"],
        text=chunk,
    )
)
```

- [ ] **Step 5: Add graph indexing function**

Add to `ingest.py` before `chunks_for_document()`:

```python
def index_graph_records(
    graph_store,
    changed_source_paths: list[str],
    removed_source_paths: list[str],
    graph_records_by_source: dict[str, list],
    metadata_by_source: dict[str, dict[str, object]],
) -> None:
    graph_store.setup()
    try:
        for source_path in removed_source_paths + changed_source_paths:
            graph_store.delete_source(source_path)
        for source_path in changed_source_paths:
            metadata = metadata_by_source[source_path]
            graph_store.upsert_document(
                source_path=source_path,
                source_name=str(metadata["source_name"]),
                title=str(metadata["title"]),
                doc_type=str(metadata["doc_type"]),
                visibility=str(metadata["visibility"]),
            )
            for record in graph_records_by_source.get(source_path, []):
                chunk_index = int(record.chunk_id.rsplit("#", 1)[1])
                graph_store.upsert_chunk(
                    chunk_id=record.chunk_id,
                    source_path=record.source_path,
                    chunk_index=chunk_index,
                    citation=record.citation,
                    text_preview=record.text_preview,
                )
                for entity in record.entities:
                    graph_store.upsert_entity(
                        name=entity.name,
                        normalized_name=entity.normalized_name,
                        entity_type=entity.entity_type,
                    )
                    graph_store.link_chunk_entity(record.chunk_id, entity.normalized_name)
                for relation in record.relations:
                    graph_store.upsert_entity_relation(
                        relation.source,
                        relation.target,
                        relation.relation_type,
                    )
    finally:
        graph_store.close()
```

- [ ] **Step 6: Call graph indexing from main**

After the Chroma `collection.add(...)` block and before `save_manifest(...)`, add:

```python
    graph_store = graph_store_from_env(os.environ)
    index_graph_records(
        graph_store=graph_store,
        changed_source_paths=changed,
        removed_source_paths=removed,
        graph_records_by_source=graph_records_by_source,
        metadata_by_source=metadata_by_source,
    )
```

- [ ] **Step 7: Run ingest tests**

Run:

```bash
.venv/bin/python -m unittest tests/test_ingest.py -v
```

Expected:

```text
OK
```

- [ ] **Step 8: Commit**

Run:

```bash
git add ingest.py tests/test_ingest.py
git commit -m "feat: index graph records during ingest"
```

---

### Task 5: Document Graph Configuration

**Files:**
- Modify: `.env.example`
- Modify: `README.md`

- [ ] **Step 1: Update `.env.example`**

Add below `RAG_DOC_TYPE=knowledge`:

```text
RAG_ENABLE_GRAPH=false
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-neo4j-password
NEO4J_DATABASE=neo4j
```

- [ ] **Step 2: Update README environment block**

Add the same graph settings to the README `.env` example. Keep `RAG_ENABLE_GRAPH=false` by default so the project works without Neo4j.

- [ ] **Step 3: Add README section**

Add this section after "当前来源多样性方式":

```markdown
## 当前知识图谱方式

项目可以选择性把文档、chunk、实体和关系写入 Neo4j：

```text
RAG_ENABLE_GRAPH=false
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-neo4j-password
NEO4J_DATABASE=neo4j
```

默认关闭图谱索引，所以没有安装 Neo4j 时，`python ingest.py` 仍然只写 Chroma。打开 `RAG_ENABLE_GRAPH=true` 并配置 Neo4j 后，ingest 会额外写入：

- `Document`
- `Chunk`
- `Entity`
- `HAS_CHUNK`
- `MENTIONS`
- `MENTIONED_IN`
- `RELATED_TO`

第一版实体关系抽取是确定性规则：标题、英文缩写、中文技术术语会被识别为实体，同一个 chunk 里共同出现的实体会建立 `RELATED_TO`。这比 LLM 抽取更保守，但更适合学习和测试。后续可以把抽取器替换成 DeepSeek JSON 抽取。
```

- [ ] **Step 4: Commit**

Run:

```bash
git add .env.example README.md
git commit -m "docs: document graph indexing configuration"
```

---

### Task 6: Verify Full Phase 1

**Files:**
- Read only unless tests reveal an implementation bug.

- [ ] **Step 1: Run focused tests**

Run:

```bash
.venv/bin/python -m unittest tests/test_entity_extraction.py tests/test_graph_store.py tests/test_ingest.py -v
```

Expected:

```text
OK
```

- [ ] **Step 2: Run full unit test suite**

Run:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Expected:

```text
OK
```

- [ ] **Step 3: Run syntax check**

Run:

```bash
.venv/bin/python -m compileall rag_app ingest.py ask.py eval_retrieval.py eval_answers.py
```

Expected:

```text
Listing 'rag_app'...
```

No Python syntax errors should appear.

- [ ] **Step 4: Run Chroma-only ingestion fallback**

Run with graph disabled:

```bash
RAG_ENABLE_GRAPH=false RAG_EMBEDDING_LOCAL_ONLY=true .venv/bin/python ingest.py
```

Expected:

```text
No document content changes detected; Chroma index is up to date.
```

or:

```text
Indexed ... changed chunks from ... changed documents into .chroma.
```

Either output is acceptable. The command must not require Neo4j.

- [ ] **Step 5: Commit final fixes if needed**

If verification required fixes, commit them:

```bash
git add rag_app tests ingest.py README.md .env.example requirements.txt
git commit -m "fix: stabilize graph rag foundation"
```

If no fixes were required, skip this commit.

---

## Self-Review Notes

- Spec coverage: This plan covers the graph configuration, graph store, entity extraction, ingestion integration, docs, and tests from the approved spec.
- Deferred intentionally: Agent/ReAct, graph retrieval prompting, API graph endpoints, and multimodal ingestion are separate implementation plans.
- Type consistency: `Entity.normalized_name`, `Relation.relation_type`, and `GraphChunkRecord.chunk_id` are used consistently across extraction, graph store, and ingest.
- Fallback behavior: Graph mode stays disabled unless `RAG_ENABLE_GRAPH=true` and Neo4j credentials are present.
