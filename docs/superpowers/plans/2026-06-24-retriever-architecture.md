# Retriever Architecture Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将现有 RAG 检索逻辑拆成独立的 vector、keyword、knowledge_graph 检索器，并通过统一编排器供 RAG service 调用。

**Architecture:** 新增 `rag_app/retrievers/` 模块，定义统一的 `RetrievalQuery`、`RetrievalHit`、`Retriever` 接口。`VectorRetriever` 封装 Chroma 向量召回，`KeywordRetriever` 封装精确匹配和词法召回，`KnowledgeGraphRetriever` 只保留占位接口并返回 warning。`RetrieverOrchestrator` 负责调用启用的检索器、融合、rerank、去重、多源限制和上下文压缩。

**Tech Stack:** Python dataclass、Chroma collection、现有 `hybrid.py`、`reranking.py`、`redundancy.py`、`diversity.py`、`context_packing.py`。

---

### Task 1: 定义检索器接口

**Files:**
- Create: `rag_app/retrievers/schemas.py`
- Create: `rag_app/retrievers/base.py`
- Create: `rag_app/retrievers/__init__.py`
- Test: `tests/test_retrievers.py`

- [ ] **Step 1: Write the failing test**

```python
from rag_app.retrievers import RetrievalHit, RetrievalQuery


def test_retrieval_hit_to_context_preserves_metadata():
    hit = RetrievalHit(
        id="knowledge/a.md#1",
        text="RAG content",
        source="a.md · RAG · chunk 1",
        metadata={"source_path": "knowledge/a.md", "title": "RAG", "chunk_index": 1},
        score=0.8,
        retriever="vector",
    )

    assert hit.to_context()["source"] == "a.md · RAG · chunk 1"
    assert hit.to_context()["retriever"] == "vector"
```

- [ ] **Step 2: Implement minimal schemas**

```python
@dataclass(frozen=True)
class RetrievalQuery:
    text: str
    rewritten: list[str]
    metadata_filter: dict[str, object] | None
    candidates: int


@dataclass(frozen=True)
class RetrievalHit:
    id: str
    text: str
    source: str
    metadata: dict[str, object]
    score: float
    retriever: str
```

### Task 2: 拆出 VectorRetriever 和 KeywordRetriever

**Files:**
- Create: `rag_app/retrievers/vector.py`
- Create: `rag_app/retrievers/keyword.py`
- Modify: `rag_app/retrieval.py`
- Test: `tests/test_retrievers.py`

- [ ] **Step 1: Add tests for vector and keyword retrievers**

```python
def test_keyword_retriever_combines_exact_and_lexical_results():
    retriever = KeywordRetriever()
    hits = retriever.retrieve(query, collection=None, contexts=contexts)
    assert [hit.source for hit in hits] == ["a.md · chunk 1", "b.md · chunk 1"]
```

- [ ] **Step 2: Move vector Chroma query into VectorRetriever**

```python
class VectorRetriever:
    name = "vector"

    def retrieve(self, query: RetrievalQuery, collection, contexts):
        ...
```

- [ ] **Step 3: Move exact and lexical search into KeywordRetriever**

```python
class KeywordRetriever:
    name = "keyword"

    def retrieve(self, query: RetrievalQuery, collection, contexts):
        exact = exact_match_search(...)
        lexical = lexical_search(...)
        return hits_from_contexts(...)
```

### Task 3: 增加 KnowledgeGraphRetriever 占位和 Orchestrator

**Files:**
- Create: `rag_app/retrievers/knowledge_graph.py`
- Create: `rag_app/retrievers/orchestrator.py`
- Modify: `rag_app/retrieval.py`
- Test: `tests/test_retrievers.py`

- [ ] **Step 1: Add graph placeholder test**

```python
def test_knowledge_graph_retriever_is_placeholder():
    result = KnowledgeGraphRetriever().retrieve(query, collection=None, contexts=[])
    assert result.hits == []
    assert result.warnings[0].code == "graph_retrieval_not_implemented"
```

- [ ] **Step 2: Add orchestrator**

```python
class RetrieverOrchestrator:
    def retrieve(self, question: str, collection, environ: dict[str, str]) -> list[dict[str, str]]:
        ...
```

### Task 4: 保持外部契约并验证

**Files:**
- Modify: `rag_app/rag_service.py`
- Modify: `README.md`
- Test: existing test suite

- [ ] **Step 1: Keep `retrieve_contexts(question, collection, environ)` as compatibility facade**

```python
def retrieve_contexts(question: str, collection, environ: dict[str, str]) -> list[dict[str, str]]:
    return RetrieverOrchestrator().retrieve(question, collection, environ)
```

- [ ] **Step 2: Run verification**

Run:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall rag_app ask.py agent_ask.py ingest.py
```

Expected:

```text
OK
```

## Self Review

- 覆盖范围：计划覆盖统一接口、vector 检索器、keyword 检索器、knowledge_graph 占位、编排器和兼容入口。
- 占位检查：`KnowledgeGraphRetriever` 的占位是产品决策，不是遗漏；它明确返回 warning，不执行真实图谱检索。
- 类型一致性：所有检索器返回 `RetrievalResult`，编排器统一转换为旧的 context dict，保证现有 RAG service/API 暂不破坏。
