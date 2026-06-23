# RAG 微服务设计

日期：2026-06-23

## 目标

把当前 RAG 项目改造成一个可以被未来 Agent 服务通过 HTTP 调用的轻量 RAG 服务。RAG 服务只返回证据包，不直接生成面向用户的最终答案。Agent 编排、工具选择、记忆策略和最终答案生成都放在 RAG 服务之外。

## 范围

这一阶段只关注 RAG 微服务边界。

包含：

- 新增以检索为中心的 RAG 服务契约。
- 让 RAG 负责 Chroma 向量检索、可选 hybrid 检索、rerank、元数据过滤和可选图谱证据。
- 在当前仓库内新增独立的 query understanding 模块。
- 新增可选的意图识别 / 查询理解接口，后续 Agent 和 RAG 都可以复用。
- RAG 检索中的 query understanding 默认关闭，只有调用方显式开启才执行。

不包含：

- 搭建 Agent 底座。
- 让 Agent 调用 RAG 服务。
- 把当前仓库拆成多个独立部署项目。
- Docker Compose、服务发现等部署工程。
- 在 RAG 证据接口里生成最终答案。

## 架构

第一阶段仍然保持一个仓库、一个 FastAPI 进程，但代码和 HTTP 契约按未来可拆分的服务边界来组织。

```text
未来 Agent
  |
  | HTTP
  v
RAG Service
  - POST /api/rag/retrieve
  - POST /api/intent/understand
  - GET  /api/rag/health
  |
  v
RAG 内部模块
  - query_understanding 模块
  - retrieval.py
  - hybrid.py
  - reranking.py
  - graph_retrieval.py
  - Chroma
  - 可选 Neo4j
```

现有前端管理接口可以暂时保留。新的微服务接口会作为更清晰的契约并行加入。

## 职责边界

### RAG Service

RAG Service 只负责证据检索。

它应该负责：

- 接收 Agent 或其他调用方传来的 query。
- 在调用方显式开启时运行 query understanding。
- 从 Chroma 检索向量上下文。
- 可选执行精确匹配、关键词检索、query rewrite、rerank 和图谱检索。
- 返回 contexts、graph evidence、sources、metadata 和 warnings。
- 避免在 `/api/rag/retrieve` 中生成最终答案。

它不应该负责：

- 决定完整 Agent 计划。
- 管理 Agent 长期记忆。
- 选择外部工具。
- 为 Agent 流程生成最终用户答案。

### Query Understanding 模块

Query understanding 被视为一种意图识别 / 查询标准化能力。它不只服务 RAG，也会服务未来 Agent，所以要从 retrieval 细节中独立出来。

当前先放在同一个仓库中：

```text
rag_app/query_understanding/
  __init__.py
  schemas.py
  service.py
  semantic_filter.py
```

以后如果复用压力变大，可以把它拆成独立服务，同时尽量保持公开接口稳定。

模块需要支持：

- `enabled=false`：不处理多轮上下文，直接返回原始 query。
- `enabled=true` 且 `strategy=semantic_filter`：选择相关历史消息、丢弃噪声历史，并生成独立检索 query。

`semantic_filter` 包含很多简化系统里所谓的 condense 能力。API 层不再暴露单独的 `condense` 模式。

### 未来 Agent

未来 Agent 默认应该把已经处理干净的 query 传给 RAG。当 Agent 希望 RAG 帮忙处理带噪声的多轮上下文时，可以显式开启 query understanding，并传入 conversation messages。

## API 契约

### `GET /api/rag/health`

返回 RAG 检索服务是否可用。

示例响应：

```json
{
  "mode": "rag-service",
  "available": true,
  "message": "RAG service is ready.",
  "lastIndexedAt": "2026-06-23 14:30:00"
}
```

### `POST /api/intent/understand`

只运行 query understanding，不执行检索。这个接口的目的是让未来 Agent 可以直接复用同一套查询理解能力。

示例请求：

```json
{
  "query": "它有什么缺点？",
  "conversation": {
    "messages": [
      {
        "role": "user",
        "content": "生产级 RAG 为什么需要 rerank？"
      },
      {
        "role": "assistant",
        "content": "rerank 可以提升候选 chunk 排序质量。"
      }
    ]
  },
  "queryUnderstanding": {
    "enabled": true,
    "strategy": "semantic_filter",
    "maxHistoryMessages": 8
  }
}
```

示例响应：

```json
{
  "original": "它有什么缺点？",
  "standalone": "生产级 RAG 中 rerank 有什么缺点？",
  "selectedMessageIndexes": [0, 1],
  "droppedMessageIndexes": [],
  "reason": "当前问题中的“它”指向上一轮讨论的 RAG rerank。",
  "warnings": []
}
```

### `POST /api/rag/retrieve`

为一个 query 检索证据。

示例请求：

```json
{
  "query": "它有什么缺点？",
  "conversation": {
    "messages": [
      {
        "role": "user",
        "content": "生产级 RAG 为什么需要 rerank？"
      },
      {
        "role": "assistant",
        "content": "rerank 可以提升候选 chunk 排序质量。"
      }
    ]
  },
  "queryUnderstanding": {
    "enabled": true,
    "strategy": "semantic_filter",
    "maxHistoryMessages": 8
  },
  "filters": {
    "visibility": "public",
    "docType": "knowledge"
  },
  "retrieval": {
    "topK": 8,
    "contextLimit": 4,
    "maxContextChars": 4000,
    "hybrid": true,
    "rerank": true,
    "queryRewrite": true,
    "graphRag": true
  },
  "responseMode": {
    "includeText": true,
    "includeGraph": true,
    "includeScores": true,
    "includeDebug": false
  },
  "requestId": "client-request-id"
}
```

最小请求：

```json
{
  "query": "生产级 RAG 中 rerank 有什么缺点？"
}
```

示例响应：

```json
{
  "requestId": "client-request-id",
  "query": {
    "original": "它有什么缺点？",
    "standalone": "生产级 RAG 中 rerank 有什么缺点？",
    "rewritten": [
      "生产级 RAG 中 rerank 有什么缺点？",
      "RAG rerank 的延迟和成本问题"
    ],
    "usedForRetrieval": [
      "生产级 RAG 中 rerank 有什么缺点？",
      "RAG rerank 的延迟和成本问题"
    ]
  },
  "queryUnderstanding": {
    "enabled": true,
    "strategy": "semantic_filter",
    "selectedMessageIndexes": [0, 1],
    "droppedMessageIndexes": [],
    "reason": "当前问题中的“它”指向上一轮讨论的 RAG rerank。"
  },
  "contexts": [
    {
      "id": "knowledge/rerank.md#2",
      "text": "Rerank 会在向量召回之后重新排序候选 chunk...",
      "source": {
        "sourcePath": "knowledge/rerank.md",
        "sourceName": "rerank.md",
        "title": "RAG rerank",
        "chunkIndex": 2,
        "citation": "knowledge/rerank.md · RAG rerank · chunk 2"
      },
      "score": {
        "vector": 0.82,
        "lexical": 3.0,
        "rerank": 0.91,
        "final": 0.91
      },
      "metadata": {
        "visibility": "public",
        "docType": "knowledge"
      }
    }
  ],
  "graphEvidence": [
    {
      "seedEntity": "RAG",
      "relatedEntity": "Rerank",
      "relation": "RELATED_TO",
      "evidenceText": "RAG 和 Rerank 在多个 chunk 中共同出现。",
      "sources": ["knowledge/rerank.md"]
    }
  ],
  "sources": [
    {
      "sourcePath": "knowledge/rerank.md",
      "title": "RAG rerank",
      "citation": "knowledge/rerank.md · RAG rerank · chunk 2"
    }
  ],
  "metadata": {
    "durationMs": 123,
    "contextCount": 4,
    "graphEvidenceCount": 1,
    "retrieval": {
      "hybrid": true,
      "rerank": true,
      "queryRewrite": true,
      "graphRag": true
    }
  },
  "warnings": []
}
```

## Query Understanding 行为

默认关闭。

关闭时：

```text
standalone query = original query
```

开启 `semantic_filter` 时：

```text
conversation messages + original query
  -> 选择相关消息
  -> 丢弃噪声消息
  -> 解析指代关系
  -> 生成独立检索 query
```

第一版实现可以是确定性、保守的。它应该避免在对话信息不足时编造实体。如果无法有把握地改写 query，就返回原始 query，并附带 warning。

后续可以在同一个接口背后接入 LLM 版本的 semantic filtering。

## 错误处理

服务应该使用可预测的 HTTP 状态码：

- `400`：请求非法、query 为空、query understanding strategy 不支持。
- `404`：检索执行成功，但没有找到相关证据。
- `503`：索引或必要本地依赖不可用。
- `502`：下游模型或图谱依赖异常失败。

图谱检索应该优雅降级。如果图谱检索失败，`/api/rag/retrieve` 仍然返回向量证据，并附带 warning。

示例 warning：

```json
{
  "code": "graph_unavailable",
  "message": "Graph retrieval failed; returned vector evidence only."
}
```

## 测试策略

测试需要覆盖：

- query understanding 关闭时返回原始 query。
- `semantic_filter` 能选择相关近期消息，并丢弃无关消息。
- `/api/intent/understand` 返回 standalone query 元数据。
- `/api/rag/retrieve` 返回 contexts，但不生成 answer。
- `/api/rag/retrieve` 支持只传 query 的最小请求。
- 图谱失败时返回 warning，而不是让整个请求失败。
- 不支持的 query understanding strategy 返回 `400`。

测试不能依赖真实 DeepSeek 网络调用。

## 演进路径

第一阶段保持一个仓库、一个 FastAPI 进程。

第二阶段让未来 Agent 调用：

```text
POST /api/intent/understand
POST /api/rag/retrieve
```

第三阶段如果出现明确复用压力，再拆成：

```text
intent-service
rag-service
agent-service
```

公开契约应该保持足够稳定，让未来拆服务主要变成部署层面的工作，而不是重写业务代码。
