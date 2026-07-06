import json
import os
import shutil
from pathlib import Path
from time import perf_counter
from typing import Literal
from urllib.parse import quote

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, model_validator
from starlette.requests import Request

from rag_app.conversations import ConversationStore
from rag_app.documents import load_documents
from rag_app.embedding import embed_texts
from rag_app.errors import explain_openai_error
from rag_app.generation import deepseek_config, generate_answer, generate_answer_stream
from rag_app.graph_retrieval import retrieve_graph_evidence
from rag_app.graph_store import graph_store_from_env
from rag_app.multimodal import media_suffixes
from rag_app.pdf import pdf_suffixes
from rag_app.prompting import build_graph_rag_prompt, build_rag_prompt, unique_sources
from rag_app.video import video_suffixes
from rag_app.query_understanding.schemas import (
    ConversationMessage as QueryConversationMessage,
    ConversationPayload,
    QueryUnderstandingConfig,
    QueryUnderstandingRequest,
    QueryUnderstandingStrategy,
)
from rag_app.query_understanding.service import understand_query
from rag_app.rag_service import (
    RagRetrieveRequest as ServiceRagRetrieveRequest,
    ResponseMode,
    RetrievalOptions,
    retrieve_evidence,
)
from rag_app.retrieval import retrieve_contexts
from rag_app.retrieval_presets import RetrievalPreset, merge_retrieval_options, retrieval_options_for_preset
from rag_app.tracing import TraceEvent, write_trace


DB_DIR = Path(".chroma")
KNOWLEDGE_DIR = Path("knowledge")
MANIFEST_PATH = Path(".rag_manifest.json")
COLLECTION_NAME = "knowledge_chunks"
SUPPORTED_UPLOAD_SUFFIXES = {".md", ".txt", ".html", ".htm"} | media_suffixes() | pdf_suffixes() | video_suffixes()

load_dotenv()

app = FastAPI(title="Minimal RAG API")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^http://(127\.0\.0\.1|localhost):\d+$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_warmup_embedding_model() -> None:
    warmup_embedding_model(os.environ)


def warmup_embedding_model(environ: dict[str, str] = os.environ) -> bool:
    if environ.get("RAG_PREWARM_EMBEDDING", "false").lower() not in {"1", "true", "yes"}:
        return False
    embed_texts(["warmup"])
    return True


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return Response(
        content=json.dumps({"detail": _json_safe_validation_errors(exc.errors())}, ensure_ascii=False),
        status_code=400,
        media_type="application/json",
    )


def _json_safe_validation_errors(errors: list[dict[str, object]]) -> list[dict[str, object]]:
    safe_errors = []
    for error in errors:
        safe_error = dict(error)
        if "ctx" in safe_error and isinstance(safe_error["ctx"], dict):
            safe_error["ctx"] = {
                key: str(value)
                for key, value in safe_error["ctx"].items()
            }
        safe_errors.append(safe_error)
    return safe_errors


class RetrievalSettingsBase(BaseModel):
    topK: int = Field(6, ge=1, le=50)
    contextLimit: int = Field(4, ge=1, le=20)
    maxContextChars: int = Field(4000, ge=500, le=20000)
    hybrid: bool = True
    rerank: bool = True
    queryRewrite: bool = True
    graphRag: bool = False

    @model_validator(mode="after")
    def validate_retrieval_bounds(self):
        if self.contextLimit > self.topK:
            raise ValueError("contextLimit must be less than or equal to topK")
        return self


class RetrievalSettings(RetrievalSettingsBase):
    topK: int = Field(6, ge=1, le=50)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    settings: RetrievalSettings


class SourceResponse(BaseModel):
    id: str
    citation: str
    sourcePath: str
    title: str
    chunkIndex: int
    score: float
    preview: str


class ChatMetadata(RetrievalSettings):
    durationMs: int


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    metadata: ChatMetadata


class DocumentResponse(BaseModel):
    id: str
    name: str
    sourcePath: str
    type: Literal["markdown", "text", "html", "image", "pdf", "video"]
    chunks: int
    status: Literal["indexed", "pending", "changed"]
    updatedAt: str


class DocumentPreviewResponse(BaseModel):
    name: str
    sourcePath: str
    type: Literal["markdown", "text", "html", "image", "pdf", "video"]
    content: str
    updatedAt: str
    imageUrl: str | None = None


class ServiceStatus(BaseModel):
    mode: Literal["backend"]
    available: bool
    message: str
    lastIndexedAt: str | None = None


class RagServiceStatus(BaseModel):
    mode: Literal["rag-service"]
    available: bool
    message: str
    lastIndexedAt: str | None = None


class IntentMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1)


class IntentConversation(BaseModel):
    messages: list[IntentMessage] = Field(default_factory=list)


class QueryUnderstandingSettings(BaseModel):
    strategy: QueryUnderstandingStrategy = QueryUnderstandingStrategy.OFF
    maxHistoryMessages: int = Field(8, ge=0, le=50)


class IntentUnderstandRequest(BaseModel):
    query: str = Field(min_length=1)
    conversation: IntentConversation = Field(default_factory=IntentConversation)
    queryUnderstanding: QueryUnderstandingSettings = Field(default_factory=QueryUnderstandingSettings)


class RagFilters(BaseModel):
    visibility: str | None = None
    docType: str | None = None
    partType: str | None = None
    sourceType: str | None = None
    authorityLevel: str | None = None
    expired: bool | None = None
    effectiveDateFrom: str | None = None
    effectiveDateTo: str | None = None


class RagRetrievalSettings(RetrievalSettingsBase):
    topK: int = Field(8, ge=1, le=50)


class RagResponseMode(BaseModel):
    includeText: bool = True
    includeGraph: bool = True
    includeScores: bool = True
    includeDebug: bool = False


class RagRetrieveApiRequest(IntentUnderstandRequest):
    filters: RagFilters = Field(default_factory=RagFilters)
    retrieval: RagRetrievalSettings = Field(default_factory=RagRetrievalSettings)
    retrievalPreset: RetrievalPreset | None = None
    responseMode: RagResponseMode = Field(default_factory=RagResponseMode)
    requestId: str | None = None


class ConversationMessage(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    createdAt: str
    sources: list[SourceResponse] | None = None
    metadata: ChatMetadata | None = None
    status: Literal["sending", "complete", "error"] | None = None
    stage: Literal["retrieving", "generating"] | None = None


class ConversationSaveRequest(BaseModel):
    id: str
    title: str | None = None
    messages: list[ConversationMessage]


class ConversationResponse(BaseModel):
    id: str
    title: str
    updatedAt: str
    messages: list[ConversationMessage]


class ConversationSummary(BaseModel):
    id: str
    title: str
    updatedAt: str
    messageCount: int


@app.get("/api/health", response_model=ServiceStatus)
def health() -> ServiceStatus:
    if not DB_DIR.exists():
        return ServiceStatus(
            mode="backend",
            available=False,
            message="后端已启动，但还没有 Chroma 索引。请先调用重建索引或运行 python ingest.py。",
        )

    last_indexed_at = _last_indexed_at()
    return ServiceStatus(
        mode="backend",
        available=True,
        message="FastAPI RAG 后端已连接。",
        lastIndexedAt=last_indexed_at,
    )


@app.get("/api/rag/health", response_model=RagServiceStatus)
def rag_health() -> RagServiceStatus:
    if not DB_DIR.exists():
        return RagServiceStatus(
            mode="rag-service",
            available=False,
            message="RAG service is running, but no Chroma index was found.",
        )
    return RagServiceStatus(
        mode="rag-service",
        available=True,
        message="RAG service is ready.",
        lastIndexedAt=_last_indexed_at(),
    )


@app.post("/api/intent/understand")
def intent_understand(request: IntentUnderstandRequest) -> dict:
    try:
        result = understand_query(_query_understanding_request(request))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return _query_understanding_result_payload(result)


@app.post("/api/rag/retrieve")
def rag_retrieve(request: RagRetrieveApiRequest) -> dict:
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query is required.")
    if not DB_DIR.exists():
        raise HTTPException(status_code=503, detail="No Chroma index found. Rebuild the index first.")
    try:
        result = retrieve_evidence(
            _rag_retrieve_request(request),
            collection=get_collection(),
            environ=os.environ,
            retrieve_contexts_fn=retrieve_contexts,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    if not result.contexts:
        raise HTTPException(status_code=404, detail="No relevant evidence found.")
    return _rag_retrieve_result_payload(result)


@app.get("/api/documents", response_model=list[DocumentResponse])
def documents() -> list[DocumentResponse]:
    chunk_counts = _manifest_chunk_counts()
    responses = []
    for path in _knowledge_files():
        source_path = _source_path(path)
        chunks = chunk_counts.get(source_path, 0)
        status = "indexed" if source_path in chunk_counts else "pending"
        responses.append(_document_response(path, chunks, status=status))
    return responses


@app.post("/api/conversations", response_model=ConversationResponse)
def save_conversation(request: ConversationSaveRequest) -> dict:
    return conversation_store().save_conversation(
        [message.model_dump(exclude_none=True) for message in request.messages],
        conversation_id=request.id,
        title=request.title,
    )


@app.get("/api/conversations", response_model=list[ConversationSummary])
def conversations() -> list[dict]:
    return conversation_store().list_conversations()


@app.get("/api/conversations/{conversation_id}", response_model=ConversationResponse)
def conversation(conversation_id: str) -> dict:
    stored_conversation = conversation_store().get_conversation(conversation_id)
    if not stored_conversation:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return stored_conversation


@app.delete("/api/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str) -> Response:
    conversation_store().delete_conversation(conversation_id)
    return Response(status_code=204)


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question is required.")
    if not DB_DIR.exists():
        raise HTTPException(status_code=503, detail="No Chroma index found. Rebuild the index first.")

    started = perf_counter()
    environ = _environ_for_settings(request.settings)

    try:
        config = deepseek_config(os.environ)
        collection = get_collection()
        contexts = retrieve_contexts(request.question, collection, environ)
        if not contexts:
            raise HTTPException(status_code=404, detail="No relevant context found.")
        graph_evidence = _retrieve_graph_evidence(request.question, contexts, environ)
        answer = generate_answer(_prompt_for_request(request.question, contexts, graph_evidence), config)
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=502, detail=explain_openai_error(error)) from error

    sources = _display_sources(contexts)
    write_trace(
        TraceEvent(
            kind="ask",
            question=request.question,
            sources=unique_sources(contexts),
            metadata={
                "duration_ms": round((perf_counter() - started) * 1000),
                "source": "fastapi",
            },
        )
    )
    return ChatResponse(
        answer=answer,
        sources=sources,
        metadata=ChatMetadata(
            **request.settings.model_dump(),
            durationMs=round((perf_counter() - started) * 1000),
        ),
    )


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question is required.")
    if not DB_DIR.exists():
        raise HTTPException(status_code=503, detail="No Chroma index found. Rebuild the index first.")

    started = perf_counter()
    environ = _environ_for_settings(request.settings)

    try:
        config = deepseek_config(os.environ)
        collection = get_collection()
        contexts = retrieve_contexts(request.question, collection, environ)
        if not contexts:
            raise HTTPException(status_code=404, detail="No relevant context found.")
        graph_evidence = _retrieve_graph_evidence(request.question, contexts, environ)
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=502, detail=explain_openai_error(error)) from error

    sources = _display_sources(contexts)
    prompt = _prompt_for_request(request.question, contexts, graph_evidence)

    def stream_events():
        answer_parts: list[str] = []
        yield _stream_event(
            {
                "type": "metadata",
                "sources": [source.model_dump(by_alias=True) for source in sources],
                "metadata": ChatMetadata(
                    **request.settings.model_dump(),
                    durationMs=round((perf_counter() - started) * 1000),
                ).model_dump(by_alias=True),
            }
        )
        try:
            for content in generate_answer_stream(prompt, config):
                answer_parts.append(content)
                yield _stream_event({"type": "delta", "content": content})
            write_trace(
                TraceEvent(
                    kind="ask",
                    question=request.question,
                    sources=unique_sources(contexts),
                    metadata={
                        "duration_ms": round((perf_counter() - started) * 1000),
                        "source": "fastapi-stream",
                        "answer_chars": len("".join(answer_parts)),
                    },
                )
            )
            yield _stream_event({"type": "done"})
        except Exception as error:
            yield _stream_event({"type": "error", "message": explain_openai_error(error)})

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/index/rebuild", response_model=ServiceStatus)
def rebuild_index() -> ServiceStatus:
    try:
        from ingest import main as ingest_main

        ingest_main()
    except SystemExit as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return health()


@app.post("/api/documents/upload", response_model=DocumentResponse)
def upload_document(file: UploadFile = File(...)) -> DocumentResponse:
    original_name = Path(file.filename or "").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_SUFFIXES:
        raise HTTPException(status_code=400, detail="Only .md, .txt, .html, .htm, .pdf, .png, .jpg, .jpeg, .webp, .mp4, .mov, .m4v and .webm files are supported.")
    if not original_name:
        raise HTTPException(status_code=400, detail="Filename is required.")

    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    destination = KNOWLEDGE_DIR / original_name
    with destination.open("wb") as output:
        shutil.copyfileobj(file.file, output)

    try:
        from ingest import main as ingest_main

        ingest_main()
    except SystemExit as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    source_path = _source_path(destination)
    chunks = _manifest_chunk_counts().get(source_path, 0)
    status = "indexed" if chunks else "pending"
    return _document_response(destination, chunks=chunks, status=status)


@app.get("/api/documents/{source_path:path}/preview", response_model=DocumentPreviewResponse)
def document_preview(source_path: str) -> DocumentPreviewResponse:
    normalized_source_path = _normalize_source_path(source_path)
    destination = _knowledge_file_path(normalized_source_path)
    if not destination.exists():
        raise HTTPException(status_code=404, detail="Document not found.")

    return DocumentPreviewResponse(
        name=destination.name,
        sourcePath=normalized_source_path,
        type=_document_type(destination),
        content=_document_preview_content(destination, normalized_source_path),
        updatedAt=_mtime(destination),
        imageUrl=_document_raw_url(normalized_source_path) if _is_image(destination) else None,
    )


@app.get("/api/documents/{source_path:path}/raw")
def document_raw(source_path: str) -> FileResponse:
    normalized_source_path = _normalize_source_path(source_path)
    destination = _knowledge_file_path(normalized_source_path)
    if not destination.exists():
        raise HTTPException(status_code=404, detail="Document not found.")
    if not _is_image(destination):
        raise HTTPException(status_code=400, detail="Raw preview is only available for image documents.")
    return FileResponse(destination)


@app.delete("/api/documents/{source_path:path}", response_model=ServiceStatus)
def delete_document(source_path: str) -> ServiceStatus:
    normalized_source_path = _normalize_source_path(source_path)
    destination = _knowledge_file_path(normalized_source_path)

    if destination.exists():
        destination.unlink()

    try:
        collection = get_collection()
        collection.delete(where={"source_path": normalized_source_path})
    except Exception:
        if destination.exists():
            raise

    return health()


def get_collection():
    chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
    return chroma_client.get_collection(COLLECTION_NAME)


def conversation_store() -> ConversationStore:
    return ConversationStore()


def _environ_for_settings(settings: RetrievalSettings) -> dict[str, str]:
    environ = dict(os.environ)
    environ.update(
        {
            "RAG_RETRIEVAL_CANDIDATES": str(settings.topK),
            "RAG_CONTEXT_LIMIT": str(settings.contextLimit),
            "RAG_CONTEXT_MAX_CHARS": str(settings.maxContextChars),
            "RAG_ENABLE_HYBRID": str(settings.hybrid).lower(),
            "RAG_ENABLE_RERANK": str(settings.rerank).lower(),
            "RAG_ENABLE_QUERY_REWRITE": str(settings.queryRewrite).lower(),
            "RAG_ENABLE_GRAPH": str(settings.graphRag).lower(),
        }
    )
    return environ


def _retrieve_graph_evidence(question: str, contexts: list[dict[str, str]], environ: dict[str, str]) -> list:
    if environ.get("RAG_ENABLE_GRAPH", "false").lower() not in {"1", "true", "yes", "on"}:
        return []
    graph_store = None
    try:
        graph_store = graph_store_from_env(environ)
        return retrieve_graph_evidence(question, contexts, graph_store, environ)
    except Exception:
        return []
    finally:
        if graph_store is not None:
            graph_store.close()


def _prompt_for_request(question: str, contexts: list[dict[str, str]], graph_evidence: list) -> str:
    if graph_evidence:
        return build_graph_rag_prompt(question, contexts, graph_evidence)
    return build_rag_prompt(question, contexts)


def _source_response(index: int, context: dict[str, str]) -> SourceResponse:
    source_path = context.get("source_path", "")
    citation = context.get("source", source_path or f"source {index}")
    title = context.get("title") or _title_from_citation(citation)
    chunk_index = int(context.get("chunk_index") or index)
    text = context.get("text", "")
    return SourceResponse(
        id=f"{source_path or citation}#{chunk_index}",
        citation=citation,
        sourcePath=source_path,
        title=title,
        chunkIndex=chunk_index,
        score=float(context.get("score") or 0),
        preview=text[:180],
    )


def _display_sources(contexts: list[dict[str, str]]) -> list[SourceResponse]:
    if not contexts:
        return []
    return [_source_response(1, contexts[0])]


def _stream_event(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _query_understanding_request(request: IntentUnderstandRequest) -> QueryUnderstandingRequest:
    return QueryUnderstandingRequest(
        query=request.query,
        conversation=ConversationPayload(
            messages=[
                QueryConversationMessage(role=message.role, content=message.content)
                for message in request.conversation.messages
            ]
        ),
        query_understanding=QueryUnderstandingConfig(
            strategy=request.queryUnderstanding.strategy,
            max_history_messages=request.queryUnderstanding.maxHistoryMessages,
        ),
    )


def _rag_retrieve_request(request: RagRetrieveApiRequest) -> ServiceRagRetrieveRequest:
    retrieval = merge_retrieval_options(
        retrieval_options_for_preset(request.retrievalPreset),
        request.retrieval.model_dump(include=request.retrieval.model_fields_set),
    )
    return ServiceRagRetrieveRequest(
        query=request.query,
        conversation=_query_understanding_request(request).conversation,
        query_understanding=_query_understanding_request(request).query_understanding,
        filters={
            key: value
            for key, value in {
                "visibility": request.filters.visibility,
                "docType": request.filters.docType,
                "partType": request.filters.partType,
                "sourceType": request.filters.sourceType,
                "authorityLevel": request.filters.authorityLevel,
                "expired": _optional_bool_string(request.filters.expired),
                "effectiveDateFrom": request.filters.effectiveDateFrom,
                "effectiveDateTo": request.filters.effectiveDateTo,
            }.items()
            if value is not None
        },
        retrieval=retrieval,
        response_mode=ResponseMode(
            include_text=request.responseMode.includeText,
            include_graph=request.responseMode.includeGraph,
            include_scores=request.responseMode.includeScores,
            include_debug=request.responseMode.includeDebug,
        ),
        request_id=request.requestId,
    )


def _optional_bool_string(value: bool | None) -> str | None:
    if value is None:
        return None
    return str(value).lower()


def _query_understanding_result_payload(result) -> dict:
    return {
        "original": result.original,
        "standalone": result.standalone,
        "selectedMessageIndexes": result.selected_message_indexes,
        "droppedMessageIndexes": result.dropped_message_indexes,
        "reason": result.reason,
        "warnings": [_warning_payload(warning) for warning in result.warnings],
    }


def _rag_retrieve_result_payload(result) -> dict:
    return {
        "requestId": result.request_id,
        "query": {
            "original": result.query.original,
            "standalone": result.query.standalone,
            "rewritten": result.query.rewritten,
            "usedForRetrieval": result.query.used_for_retrieval,
        },
        "queryUnderstanding": {
            "strategy": result.query_understanding.strategy,
            "selectedMessageIndexes": result.query_understanding.selected_message_indexes,
            "droppedMessageIndexes": result.query_understanding.dropped_message_indexes,
            "reason": result.query_understanding.reason,
        },
        "contexts": [_context_payload(context) for context in result.contexts],
        "graphEvidence": result.graph_evidence,
        "sources": [_source_info_payload(source) for source in result.sources],
        "metadata": {
            "durationMs": result.metadata.duration_ms,
            "contextCount": result.metadata.context_count,
            "graphEvidenceCount": result.metadata.graph_evidence_count,
            "retrieval": result.metadata.retrieval,
        },
        "warnings": [_warning_payload(warning) for warning in result.warnings],
    }


def _context_payload(context) -> dict:
    return {
        "id": context.id,
        "text": context.text,
        "source": _source_info_payload(context.source),
        "score": {
            "vector": context.score.vector,
            "lexical": context.score.lexical,
            "rerank": context.score.rerank,
            "final": context.score.final,
        },
        "metadata": context.metadata,
    }


def _source_info_payload(source) -> dict:
    return {
        "sourcePath": source.source_path,
        "sourceName": source.source_name,
        "title": source.title,
        "chunkIndex": source.chunk_index,
        "citation": source.citation,
    }


def _warning_payload(warning) -> dict:
    return {"code": warning.code, "message": warning.message}


def _document_response(
    path: Path,
    chunks: int,
    status: Literal["indexed", "pending", "changed"] = "indexed",
) -> DocumentResponse:
    source_path = path.as_posix()
    source_path = _source_path(path)
    return DocumentResponse(
        id=source_path,
        name=path.name,
        sourcePath=source_path,
        type=_document_type(path),
        chunks=chunks,
        status=status,
        updatedAt=_mtime(path),
    )


def _document_type(path: Path) -> Literal["markdown", "text", "html", "image", "pdf", "video"]:
    suffix = path.suffix.lower()
    if suffix in media_suffixes():
        return "image"
    if suffix in pdf_suffixes():
        return "pdf"
    if suffix in video_suffixes():
        return "video"
    if suffix == ".md":
        return "markdown"
    if suffix in {".html", ".htm"}:
        return "html"
    return "text"


def _knowledge_files() -> list[Path]:
    if not KNOWLEDGE_DIR.exists() or not KNOWLEDGE_DIR.is_dir():
        return []
    return [
        path
        for path in sorted(KNOWLEDGE_DIR.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_UPLOAD_SUFFIXES
    ]


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in media_suffixes()


def _document_preview_content(path: Path, source_path: str) -> str:
    if not _is_image(path) and path.suffix.lower() not in pdf_suffixes():
        return path.read_text(encoding="utf-8")
    for document in load_documents(KNOWLEDGE_DIR):
        if _source_path(document.source) == source_path:
            return document.text
    return "图片已上传。尚未生成图片描述；请配置视觉模型或添加同名 .md/.txt 侧车描述后重新索引。"


def _document_raw_url(source_path: str) -> str:
    return f"/api/documents/{quote(source_path, safe='/')}/raw"


def _source_path(path: Path) -> str:
    source_path = path.as_posix()
    if not source_path.startswith("knowledge/"):
        return f"knowledge/{path.name}"
    return source_path


def _normalize_source_path(source_path: str) -> str:
    path = Path(source_path)
    if path.is_absolute() or ".." in path.parts:
        raise HTTPException(status_code=400, detail="Document path must stay inside knowledge/.")
    if path.parts and path.parts[0] == "knowledge":
        path = Path(*path.parts[1:])
    if path.suffix.lower() not in SUPPORTED_UPLOAD_SUFFIXES:
        raise HTTPException(status_code=400, detail="Only knowledge documents can be deleted.")
    return f"knowledge/{path.as_posix()}"


def _knowledge_file_path(source_path: str) -> Path:
    relative = Path(source_path).relative_to("knowledge")
    destination = (KNOWLEDGE_DIR / relative).resolve()
    root = KNOWLEDGE_DIR.resolve()
    if root != destination and root not in destination.parents:
        raise HTTPException(status_code=400, detail="Document path must stay inside knowledge/.")
    return destination


def _manifest_chunk_counts() -> dict[str, int]:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        import json

        manifest = json.loads(MANIFEST_PATH.read_text())
    except Exception:
        return {}
    return {
        source_path: int(entry.get("chunk_count", 0))
        for source_path, entry in manifest.items()
        if isinstance(entry, dict)
    }


def _last_indexed_at() -> str | None:
    if MANIFEST_PATH.exists():
        return _mtime(MANIFEST_PATH)
    if DB_DIR.exists():
        return _mtime(DB_DIR)
    return None


def _mtime(path: Path) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def _title_from_citation(citation: str) -> str:
    parts = [part.strip() for part in citation.split("·")]
    return parts[1] if len(parts) > 1 else parts[0]
