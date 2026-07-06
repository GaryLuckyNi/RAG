# Retrieval Quality Upgrades Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不实现真实 Knowledge Graph retrieval 的前提下，补齐检索评估、debug trace、metadata filter、retrieval preset 和本地 keyword scoring 升级。

**Architecture:** API 层负责 preset 展开、参数校验和 filter 入参；retrieval 层负责将 filter 转为 Chroma metadata filter；retriever orchestrator 在 `includeDebug=true` 时返回候选链路；keyword retriever 内部升级为轻量 BM25；评估脚本输出结构化指标。

**Tech Stack:** FastAPI/Pydantic、unittest、Chroma metadata filter、本地 Python BM25、JSONL eval cases。

---

### Task 1: Retrieval Preset And Filters

**Files:**
- Create: `rag_app/retrieval_presets.py`
- Modify: `rag_app/api.py`
- Modify: `rag_app/rag_service.py`
- Modify: `rag_app/filters.py`
- Test: `tests/test_api.py`, `tests/test_filters.py`

- [ ] Add tests for `retrievalPreset=simple` defaults and explicit retrieval fields overriding preset fields.
- [ ] Add tests for filter payload fields `partType`, `sourceType`, `authorityLevel`, `expired`, `effectiveDateFrom`, `effectiveDateTo`.
- [ ] Implement preset expansion before converting API request into `RetrievalOptions`.
- [ ] Extend `RagFilters` and metadata filter conversion.

### Task 2: Debug Trace

**Files:**
- Modify: `rag_app/retrievers/orchestrator.py`
- Modify: `rag_app/retrieval.py`
- Modify: `rag_app/rag_service.py`
- Modify: `rag_app/api.py`
- Test: `tests/test_retrievers.py`, `tests/test_rag_service.py`, `tests/test_api.py`

- [ ] Add tests showing `includeDebug=false` keeps existing response small.
- [ ] Add tests showing `includeDebug=true` returns retriever names and candidate stages.
- [ ] Implement `OrchestratedRetrieval.debug`.
- [ ] Thread debug info through `RagRetrieveResult.metadata.retrieval`.

### Task 3: Keyword Retriever BM25

**Files:**
- Modify: `rag_app/hybrid.py`
- Modify: `rag_app/retrievers/keyword.py`
- Test: `tests/test_hybrid.py`, `tests/test_retrievers.py`

- [ ] Add test showing repeated rare query terms rank above generic term overlap.
- [ ] Implement local BM25 scoring over candidate contexts.
- [ ] Keep exact-match boost through existing exact search and RRF.

### Task 4: Retrieval Evaluation Metrics

**Files:**
- Modify: `rag_app/evals.py`
- Modify: `eval_retrieval.py`
- Test: `tests/test_evals.py`

- [ ] Add tests for `recall_at_k`, `mrr`, and `source_hit_rate`.
- [ ] Update CLI output to print metric summary.
- [ ] Preserve existing JSONL case format.

### Task 5: Documentation And Verification

**Files:**
- Modify: `README.md`

- [ ] Document retrieval presets, debug trace, extended filters, BM25 keyword scoring, and eval metrics.
- [ ] Run `.venv/bin/python -m unittest discover -s tests -v`.
- [ ] Run `.venv/bin/python -m compileall rag_app ask.py agent_ask.py ingest.py`.

## Self Review

- Coverage: includes all five requested items and explicitly excludes real KG retrieval.
- Placeholder scan: no TODO markers; each task has concrete files and expected tests.
- Type consistency: API names use existing camelCase style; internal code keeps snake_case dataclasses.
