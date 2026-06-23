# RAG Microservice Design

Date: 2026-06-23

## Goal

Turn the current RAG project into a lightweight RAG service that can be called by a future Agent service over HTTP. The RAG service should return evidence packages, not final user-facing answers. Agent orchestration, tool choice, memory policy, and final answer generation will be handled outside this service.

## Scope

This phase focuses only on the RAG microservice boundary.

In scope:

- Add a retrieval-first RAG service contract.
- Keep RAG responsible for Chroma vector retrieval, optional hybrid retrieval, rerank, metadata filters, and optional graph evidence.
- Add a standalone query understanding module inside this repository.
- Add an optional intent/query-understanding endpoint that Agent and RAG can both use later.
- Make query understanding opt-in for RAG retrieval.

Out of scope:

- Building the Agent base.
- Making Agent call the RAG service.
- Splitting this repository into multiple deployable projects.
- Docker Compose or service discovery.
- Final answer generation inside the RAG evidence endpoint.

## Architecture

The first implementation remains one repository and one FastAPI process, but with service boundaries that can later be split into separate deployables.

```text
Future Agent
  |
  | HTTP
  v
RAG Service
  - POST /api/rag/retrieve
  - POST /api/intent/understand
  - GET  /api/rag/health
  |
  v
RAG internals
  - query_understanding module
  - retrieval.py
  - hybrid.py
  - reranking.py
  - graph_retrieval.py
  - Chroma
  - optional Neo4j
```

The existing frontend/backend endpoints can remain for now. New microservice-oriented endpoints should be introduced alongside them with a clean contract.

## Responsibilities

### RAG Service

The RAG service owns evidence retrieval.

It should:

- Accept a query from an Agent or caller.
- Optionally run query understanding when explicitly enabled.
- Retrieve vector contexts from Chroma.
- Optionally run exact match, lexical search, query rewrite, rerank, and graph retrieval.
- Return contexts, graph evidence, sources, metadata, and warnings.
- Avoid generating final answers in `/api/rag/retrieve`.

It should not:

- Decide the full Agent plan.
- Manage long-term Agent memory.
- Choose external tools.
- Produce the final user-facing answer for the Agent flow.

### Query Understanding Module

Query understanding is treated as an intent/query-normalization capability. It is useful to both RAG and future Agent flows, so it should be isolated from retrieval implementation details.

For now it lives in this repository:

```text
rag_app/query_understanding/
  __init__.py
  schemas.py
  service.py
  semantic_filter.py
```

Later it can become a separate service without changing the public contract much.

The module should support:

- `enabled=false`: return the original query unchanged.
- `enabled=true` with `strategy=semantic_filter`: select relevant conversation messages, drop noisy history, and produce a standalone retrieval query.

`semantic_filter` includes the role that simpler systems call condense. The API should not expose a separate `condense` mode.

### Future Agent

The future Agent should usually send a clean query directly to RAG. When the Agent wants RAG to help with noisy multi-turn context, it can enable query understanding and pass conversation messages.

## API Contract

### `GET /api/rag/health`

Returns whether the RAG retrieval service is available.

Example response:

```json
{
  "mode": "rag-service",
  "available": true,
  "message": "RAG service is ready.",
  "lastIndexedAt": "2026-06-23 14:30:00"
}
```

### `POST /api/intent/understand`

Runs query understanding without retrieval. This endpoint exists so the future Agent can reuse the same query understanding module directly.

Example request:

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

Example response:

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

Retrieves evidence for a query.

Example request:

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

Minimal request:

```json
{
  "query": "生产级 RAG 中 rerank 有什么缺点？"
}
```

Example response:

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

## Query Understanding Behavior

The default is off.

When off:

```text
standalone query = original query
```

When `semantic_filter` is enabled:

```text
conversation messages + original query
  -> select relevant messages
  -> drop noisy messages
  -> resolve references
  -> produce standalone query
```

The first implementation can be deterministic and conservative. It should avoid inventing entities when the conversation does not provide enough information. If it cannot confidently rewrite the query, it should return the original query and include a warning.

LLM-based semantic filtering can be added later behind the same interface.

## Error Handling

The service should use predictable HTTP status codes:

- `400`: invalid request, empty query, unsupported query understanding strategy.
- `404`: retrieval completed but no relevant evidence was found.
- `503`: index or required local dependency is not available.
- `502`: downstream model or graph dependency failed unexpectedly.

Graph retrieval should degrade gracefully. If graph retrieval fails, `/api/rag/retrieve` should still return vector contexts with a warning.

Example warning:

```json
{
  "code": "graph_unavailable",
  "message": "Graph retrieval failed; returned vector evidence only."
}
```

## Testing Strategy

Tests should cover:

- Query understanding disabled returns the original query.
- `semantic_filter` chooses relevant recent messages and drops unrelated messages.
- `/api/intent/understand` returns standalone query metadata.
- `/api/rag/retrieve` returns contexts without generating an answer.
- `/api/rag/retrieve` supports minimal requests with defaults.
- Graph failure returns warnings instead of failing the whole request.
- Invalid query understanding strategy returns `400`.

No test should require a real DeepSeek network call.

## Migration Path

Phase 1 keeps everything in one repo and one FastAPI process.

Phase 2 can let the future Agent call:

```text
POST /api/intent/understand
POST /api/rag/retrieve
```

Phase 3 can split services if reuse pressure appears:

```text
intent-service
rag-service
agent-service
```

The contract should remain stable enough that this split is mostly deployment work, not a rewrite.
