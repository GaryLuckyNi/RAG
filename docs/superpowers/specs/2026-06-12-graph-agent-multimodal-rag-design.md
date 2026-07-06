# Graph Agent Multimodal RAG Design

## Goal

Upgrade the current learning RAG project into a quasi-production GraphRAG system that still stays readable. The system will keep the existing Chroma vector retrieval pipeline, add Neo4j as a knowledge graph store, expose graph-aware retrieval to a lightweight ReAct agent, and prepare a multimodal ingestion boundary for images and future PDF/OCR support.

The first implementation target is not a full Microsoft-style GraphRAG clone. It is a realistic project skeleton with clear module boundaries, tests, tracing, and graceful fallback when optional infrastructure is not configured.

## Current Baseline

The project already has:

- Local document ingestion from `knowledge/`.
- Markdown, text, and HTML parsing.
- Chroma vector indexing.
- Local embedding model support.
- Query rewriting, exact match search, hybrid search, reranking, deduplication, source diversity, and context packing.
- DeepSeek answer generation.
- CLI entry points through `ingest.py`, `ask.py`, `eval_retrieval.py`, and `eval_answers.py`.
- FastAPI endpoints in `rag_app/api.py`.
- Trace logs in `logs/rag_traces.jsonl`.

The upgrade should extend this structure instead of replacing it with a heavy framework.

## Recommended Architecture

```mermaid
flowchart LR
  A["Documents / Images / Future PDFs"] --> B["Multimodal Loader"]
  B --> C["Document Parts"]
  C --> D["Chunking"]
  D --> E["Chroma Vector Index"]
  D --> F["Entity and Relation Extraction"]
  F --> G["Neo4j Knowledge Graph"]
  Q["User Question"] --> H["ReAct Agent"]
  H --> I["Vector Retrieval Tool"]
  H --> J["Graph Retrieval Tool"]
  H --> K["Source Inspection Tool"]
  I --> L["Evidence Fusion"]
  J --> L
  K --> L
  L --> M["DeepSeek Answer"]
```

The project will use two complementary indexes:

- **Chroma** stores semantic chunk embeddings and remains the primary high-recall retriever.
- **Neo4j** stores documents, chunks, entities, and relationships. It adds entity-centric expansion and relationship evidence.

The ReAct agent sits above retrieval. It decides whether to use vector retrieval, graph retrieval, source inspection, or a final answer tool.

## Data Model

Neo4j node labels:

- `Document`
  - `source_path`
  - `source_name`
  - `title`
  - `doc_type`
  - `visibility`
- `Chunk`
  - `chunk_id`
  - `source_path`
  - `chunk_index`
  - `citation`
  - `text_preview`
- `Entity`
  - `name`
  - `normalized_name`
  - `entity_type`
- `MediaAsset`
  - `asset_id`
  - `source_path`
  - `mime_type`
  - `description`

Neo4j relationships:

- `(Document)-[:HAS_CHUNK]->(Chunk)`
- `(Chunk)-[:MENTIONS]->(Entity)`
- `(Entity)-[:MENTIONED_IN]->(Chunk)`
- `(Entity)-[:RELATED_TO]->(Entity)`
- `(Document)-[:HAS_MEDIA]->(MediaAsset)`
- `(MediaAsset)-[:DESCRIBED_BY]->(Chunk)`

The first implementation can derive `RELATED_TO` from co-occurrence in the same chunk or section. Later versions can replace that with DeepSeek JSON extraction or a domain-specific extractor.

## New Modules

### `rag_app/graph_store.py`

Responsibilities:

- Read Neo4j configuration from environment variables.
- Create constraints and indexes.
- Upsert `Document`, `Chunk`, `Entity`, and `MediaAsset` nodes.
- Upsert graph relationships.
- Query neighboring entities and chunks.
- Return empty results when graph support is disabled.

Environment variables:

```text
RAG_ENABLE_GRAPH=true
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-password
NEO4J_DATABASE=neo4j
```

If `RAG_ENABLE_GRAPH` is not true or Neo4j credentials are missing, ingestion and retrieval continue with Chroma only.

### `rag_app/entity_extraction.py`

Responsibilities:

- Extract candidate entities from chunk text.
- Normalize entity names.
- Build simple relations from co-occurrence.
- Expose a future LLM extraction interface without requiring it in the first implementation.

First implementation strategy:

- Extract Markdown headings as high-confidence entities.
- Extract English acronyms such as `RAG`, `API`, `LLM`.
- Extract repeated Chinese technical terms with conservative regex rules.
- Create `RELATED_TO` between entities that appear in the same chunk.

The extractor must return structured objects, not raw strings, so it can later be replaced by a DeepSeek JSON extractor.

### `rag_app/graph_retrieval.py`

Responsibilities:

- Start from vector-retrieved contexts.
- Extract entities from the user question and retrieved chunks.
- Query Neo4j for neighboring entities and related chunks.
- Return graph evidence in a prompt-friendly format.

Initial retrieval flow:

1. Run existing `retrieve_contexts()`.
2. Extract entity candidates from the question and retrieved chunks.
3. Query Neo4j for matching entities.
4. Expand one hop to related entities and chunks.
5. Convert graph results into `GraphEvidence` records.
6. Merge vector evidence and graph evidence for final prompting.

### `rag_app/agent.py`

Responsibilities:

- Implement a lightweight ReAct loop without depending on LangChain or LangGraph at first.
- Register tools with names, descriptions, and callable functions.
- Log every ReAct step.
- Stop safely after a configurable number of steps.

Initial tools:

- `retrieve_vector_context(question)`
- `retrieve_graph_context(question, vector_contexts)`
- `inspect_sources(sources)`
- `answer_with_evidence(question, vector_contexts, graph_evidence)`

Trace fields:

- `thought`
- `action`
- `action_input`
- `observation`
- `step_index`
- `duration_ms`

The agent can be upgraded to LangGraph later because the tool boundary will already be explicit.

### `rag_app/multimodal.py`

Responsibilities:

- Normalize text and media inputs into a common `DocumentPart` structure.
- Support image metadata ingestion now.
- Provide a placeholder interface for OCR or visual description.
- Keep multimodal extraction separate from retrieval logic.

Initial supported inputs:

- `.md`
- `.txt`
- `.html`
- `.htm`
- `.png`
- `.jpg`
- `.jpeg`
- `.webp`

For images, the first version records:

- file path
- MIME type
- file name
- optional sidecar description from `<image-name>.txt` or `<image-name>.md`

If no visual model is configured, image content is indexed as metadata only. This avoids pretending that DeepSeek text chat can understand images directly.

## Ingestion Flow

`ingest.py` will be refactored lightly so the core indexing work can be reused by CLI and API.

```text
load documents and media
-> produce DocumentPart objects
-> chunk text parts
-> build metadata
-> write Chroma embeddings
-> extract entities and relations
-> write Neo4j graph records when graph is enabled
-> save manifest
```

The manifest must include graph-relevant index version data. If entity extraction rules change, affected documents should be reprocessed.

## Answering Flow

Normal non-agent RAG remains available through `ask.py` and `/api/chat`.

New agent entry points:

- `agent_ask.py`
- `/api/agent/chat`

Agent flow:

```text
question
-> ReAct step: choose vector retrieval
-> ReAct step: choose graph retrieval if entities or graph mode are available
-> ReAct step: inspect sources when evidence is weak or ambiguous
-> ReAct step: answer with evidence
```

The first version can use deterministic tool selection for readability:

- Always call vector retrieval first.
- Call graph retrieval when graph is enabled.
- Call source inspection if more than one source is returned.
- Call answer generation last.

Later, DeepSeek can choose tools dynamically through JSON tool plans.

## Prompting

The answer prompt will include separate sections:

```text
Vector Evidence:
- citation
- text

Graph Evidence:
- entity
- relation
- related entity or chunk
- source citation

Question:
...
```

The model must be instructed to:

- answer only from provided evidence,
- cite verified sources,
- distinguish vector evidence from graph relationship evidence,
- say when graph evidence is weak or only co-occurrence based.

## API Changes

New endpoints:

- `POST /api/agent/chat`
- `GET /api/graph/status`
- `GET /api/graph/entities?query=...`

Existing endpoints remain compatible.

`RetrievalSettings` should add:

- `graph: bool`
- `agent: bool`
- `maxGraphHops: int`
- `maxGraphEvidence: int`

## Configuration

`.env.example` will add:

```text
RAG_ENABLE_GRAPH=false
RAG_GRAPH_MAX_HOPS=1
RAG_GRAPH_MAX_EVIDENCE=8
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-neo4j-password
NEO4J_DATABASE=neo4j
RAG_ENABLE_AGENT_TRACE=true
RAG_AGENT_MAX_STEPS=4
RAG_ENABLE_MULTIMODAL=true
```

Secrets stay in `.env`, never in `.env.example`.

## Testing

Unit tests:

- Graph config parses enabled, disabled, and missing credentials states.
- Entity extraction returns stable normalized entities.
- Relation extraction creates deterministic co-occurrence relations.
- Graph evidence formatting is prompt-safe.
- Agent tool registry rejects unknown tools.
- Agent loop stops at max steps.
- Multimodal image metadata parsing works without a vision model.

Integration-style tests with fakes:

- Fake graph store receives expected document, chunk, entity, and relation upserts.
- Graph retrieval merges vector contexts and graph evidence.
- Agent run records ReAct trace steps.

Neo4j live tests should be optional and skipped unless `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD` are configured.

## Rollout Plan

Implementation should be split into phases:

1. Add graph configuration, entity extraction, and graph store interface with tests.
2. Integrate graph writes into ingestion with graceful fallback.
3. Add graph retrieval and graph evidence prompting.
4. Add lightweight ReAct agent and `agent_ask.py`.
5. Add FastAPI agent and graph endpoints.
6. Add multimodal document part abstraction and image metadata ingestion.
7. Update README, eval cases, and trace documentation.

Each phase should leave the project runnable.

## Non-Goals For First Version

- No full community detection or global graph summarization.
- No mandatory LangChain or LangGraph dependency.
- No fake claim that text-only DeepSeek chat can inspect images.
- No production authentication or tenant isolation.
- No automatic Neo4j Docker management inside the app.

## Risks And Mitigations

- **Neo4j is not installed locally.** Graph support is optional and disabled by default.
- **Entity extraction quality is limited.** Start with deterministic rules and explicit co-occurrence labels, then upgrade to LLM extraction.
- **Agent loops can become unstable.** Use deterministic tool order first, max step limits, and full trace logging.
- **Multimodal support can be misleading.** Store image metadata and sidecar descriptions first; only enable visual understanding when a real vision/OCR provider is configured.
- **Prompt context can grow too large.** Limit graph evidence count and reuse existing context packing patterns.

## Success Criteria

- Existing Chroma-only RAG still works without Neo4j.
- When Neo4j is configured, `ingest.py` writes documents, chunks, entities, and relationships to the graph.
- A graph-aware query can return both vector evidence and graph evidence.
- `agent_ask.py` shows ReAct steps and produces a cited final answer.
- Image files can be discovered and represented as media records without breaking text ingestion.
- Unit tests and existing retrieval tests pass.
