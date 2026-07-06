# RAG 微服务实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 新增面向 Agent 的轻量 RAG 微服务接口，让服务只返回证据包，不生成最终答案。

**Architecture:** 第一版仍在同一个 FastAPI 进程中实现，但新增独立的 query understanding 模块和 `/api/rag/*`、`/api/intent/*` 服务契约。Knowledge graph 本轮不实现具体检索，只在响应结构中保留 `retrievalTypes` / `graphEvidence` 这类扩展位置，后续作为独立检索类型抽象出去。

**Tech Stack:** Python, FastAPI, Pydantic, Chroma, unittest, FastAPI TestClient.

---

## 文件结构

- 新增 `rag_app/query_understanding/schemas.py`：定义 conversation message、query understanding 配置、结果结构。
- 新增 `rag_app/query_understanding/semantic_filter.py`：实现确定性、保守的语义过滤和指代补全。
- 新增 `rag_app/query_understanding/service.py`：暴露 `understand_query()` 统一入口。
- 新增 `rag_app/rag_service.py`：把 HTTP 层需要的 RAG retrieve 逻辑从 `api.py` 中抽出来。
- 修改 `rag_app/api.py`：新增 `/api/rag/health`、`/api/intent/understand`、`/api/rag/retrieve`。
- 新增 `tests/test_query_understanding.py`：覆盖 query understanding。
- 新增 `tests/test_rag_service.py`：覆盖 RAG 服务编排。
- 修改 `tests/test_api.py`：覆盖新增 HTTP 契约。
- 修改 `README.md`：补充 RAG 微服务调用说明。

## 约束

- 不实现新的 knowledge graph 检索。
- 不让 `/api/rag/retrieve` 调用 DeepSeek 生成答案。
- 默认 `queryUnderstanding.strategy=off`。
- `semantic_filter` 不依赖真实大模型网络调用。
- 现有 `/api/chat`、`/api/chat/stream`、文档管理接口保持兼容。

## Task 1: Query Understanding 模块

**Files:**
- Create: `rag_app/query_understanding/__init__.py`
- Create: `rag_app/query_understanding/schemas.py`
- Create: `rag_app/query_understanding/semantic_filter.py`
- Create: `rag_app/query_understanding/service.py`
- Test: `tests/test_query_understanding.py`

- [ ] Step 1: 写失败测试，覆盖关闭时返回原始 query。
- [ ] Step 2: 写失败测试，覆盖 `semantic_filter` 使用最近相关历史补全“它/这个/那个”等指代问题。
- [ ] Step 3: 写失败测试，覆盖无关历史会被 dropped。
- [ ] Step 4: 实现 schema 和 deterministic semantic filter。
- [ ] Step 5: 运行 `tests/test_query_understanding.py`。

## Task 2: RAG Service 编排层

**Files:**
- Create: `rag_app/rag_service.py`
- Test: `tests/test_rag_service.py`

- [ ] Step 1: 写失败测试，确认 retrieve 返回 contexts、sources、metadata、warnings，不包含 answer。
- [ ] Step 2: 写失败测试，确认最小请求使用默认 retrieval 配置。
- [ ] Step 3: 写失败测试，确认 query understanding 开启时使用 standalone query 检索。
- [ ] Step 4: 写失败测试，确认 knowledge graph 本轮不调用具体 graph 逻辑，只返回空 `graphEvidence` 和可解释 warning。
- [ ] Step 5: 实现 `retrieve_evidence()` 和响应转换。
- [ ] Step 6: 运行 `tests/test_rag_service.py`。

## Task 3: FastAPI 微服务接口

**Files:**
- Modify: `rag_app/api.py`
- Test: `tests/test_api.py`

- [ ] Step 1: 写失败测试，覆盖 `GET /api/rag/health`。
- [ ] Step 2: 写失败测试，覆盖 `POST /api/intent/understand`。
- [ ] Step 3: 写失败测试，覆盖 `POST /api/rag/retrieve` 最小请求。
- [ ] Step 4: 写失败测试，确认 `/api/rag/retrieve` 不返回 `answer`。
- [ ] Step 5: 在 `api.py` 中接入新 schema 和 service。
- [ ] Step 6: 运行 `tests/test_api.py`。

## Task 4: 文档与回归

**Files:**
- Modify: `README.md`

- [ ] Step 1: 补充 RAG 微服务接口说明。
- [ ] Step 2: 运行聚焦测试。
- [ ] Step 3: 运行完整测试。
- [ ] Step 4: 运行 compileall。

## 验证命令

```bash
.venv/bin/python -m unittest tests/test_query_understanding.py tests/test_rag_service.py tests/test_api.py -v
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall rag_app ask.py agent_ask.py ingest.py
```
