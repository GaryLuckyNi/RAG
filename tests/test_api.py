import unittest
import json
from unittest import mock
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from rag_app.api import app, warmup_embedding_model

class FakeCollection:
    metadata = {"embedding_model": "test-model"}

    def __init__(self):
        self.deleted_where = None

    def count(self):
        return 2

    def delete(self, where):
        self.deleted_where = where


class ApiTest(unittest.TestCase):
    def test_health_reports_backend_mode(self):
        with TestClient(app) as client:
            response = client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["mode"], "backend")
        self.assertTrue(payload["available"])

    def test_rag_health_reports_rag_service_mode(self):
        with TestClient(app) as client:
            response = client.get("/api/rag/health")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["mode"], "rag-service")
        self.assertTrue(payload["available"])

    def test_warmup_embedding_model_runs_when_enabled(self):
        with mock.patch("rag_app.api.embed_texts") as embed_texts:
            warmed = warmup_embedding_model({"RAG_PREWARM_EMBEDDING": "true"})

        self.assertTrue(warmed)
        embed_texts.assert_called_once_with(["warmup"])

    def test_warmup_embedding_model_skips_when_disabled(self):
        with mock.patch("rag_app.api.embed_texts") as embed_texts:
            warmed = warmup_embedding_model({"RAG_PREWARM_EMBEDDING": "false"})

        self.assertFalse(warmed)
        embed_texts.assert_not_called()

    def test_intent_understand_returns_standalone_query(self):
        with TestClient(app) as client:
            response = client.post(
                "/api/intent/understand",
                json={
                    "query": "它有什么缺点？",
                    "conversation": {
                        "messages": [
                            {"role": "user", "content": "生产级 RAG 为什么需要 rerank？"},
                            {"role": "assistant", "content": "rerank 可以提升候选 chunk 排序质量。"},
                        ]
                    },
                    "queryUnderstanding": {"strategy": "semantic_filter"},
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["original"], "它有什么缺点？")
        self.assertEqual(payload["standalone"], "生产级 RAG 中 rerank 有什么缺点？")
        self.assertEqual(payload["selectedMessageIndexes"], [0, 1])

    def test_intent_understand_rejects_invalid_strategy_at_gateway(self):
        with TestClient(app) as client:
            response = client.post(
                "/api/intent/understand",
                json={
                    "query": "RAG 是什么？",
                    "queryUnderstanding": {"strategy": "condense"},
                },
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("strategy", str(response.json()["detail"]))

    def test_intent_understand_accepts_off_strategy(self):
        with TestClient(app) as client:
            response = client.post(
                "/api/intent/understand",
                json={
                    "query": "它有什么缺点？",
                    "queryUnderstanding": {"strategy": "off"},
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["standalone"], "它有什么缺点？")

    def test_rag_retrieve_returns_evidence_package_without_answer(self):
        with TestClient(app) as client:
            with mock.patch("rag_app.api.get_collection", return_value=FakeCollection()):
                with mock.patch(
                    "rag_app.api.retrieve_contexts",
                    return_value=[
                        {
                            "source": "example.md · RAG 入门示例 · chunk 1",
                            "source_path": "knowledge/example.md",
                            "title": "RAG 入门示例",
                            "chunk_index": 1,
                            "score": 0.91,
                            "text": "RAG 是检索增强生成。",
                        }
                    ],
                ):
                    response = client.post("/api/rag/retrieve", json={"query": "RAG 是什么？"})

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertNotIn("answer", payload)
        self.assertEqual(payload["query"]["standalone"], "RAG 是什么？")
        self.assertEqual(payload["contexts"][0]["source"]["sourcePath"], "knowledge/example.md")
        self.assertEqual(payload["sources"][0]["citation"], "example.md · RAG 入门示例 · chunk 1")
        self.assertEqual(payload["metadata"]["contextCount"], 1)

    def test_rag_retrieve_applies_retrieval_preset_and_extended_filters(self):
        captured = {}

        def fake_retrieve_evidence(request, collection, environ, retrieve_contexts_fn):
            captured["request"] = request
            captured["environ"] = environ
            from rag_app.rag_service import (
                EvidenceContext,
                QueryInfo,
                QueryUnderstandingInfo,
                RagRetrieveResult,
                RetrievalMetadata,
                ScoreInfo,
                SourceInfo,
            )
            source = SourceInfo("knowledge/a.md", "a.md", "A", 1, "a.md · A · chunk 1")

            return RagRetrieveResult(
                request_id=None,
                query=QueryInfo("q", "q", ["q"], ["q"]),
                query_understanding=QueryUnderstandingInfo("off", [], [], "off"),
                contexts=[
                    EvidenceContext(
                        id="knowledge/a.md#1",
                        text="A",
                        source=source,
                        score=ScoreInfo(final=1.0),
                        metadata={},
                    )
                ],
                graph_evidence=[],
                sources=[source],
                metadata=RetrievalMetadata(0, 0, 0, {"debug": {"enabled": True}}),
                warnings=[],
            )

        with TestClient(app) as client:
            with mock.patch("rag_app.api.get_collection", return_value=FakeCollection()):
                with mock.patch("rag_app.api.retrieve_evidence", side_effect=fake_retrieve_evidence):
                    response = client.post(
                        "/api/rag/retrieve",
                        json={
                            "query": "RAG 是什么？",
                            "retrievalPreset": "simple",
                            "retrieval": {"topK": 9},
                            "filters": {
                                "partType": "table",
                                "sourceType": "pdf",
                                "authorityLevel": "official",
                                "expired": False,
                            },
                            "responseMode": {"includeDebug": True},
                        },
                    )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(captured["request"].retrieval.top_k, 9)
        self.assertEqual(captured["request"].retrieval.context_limit, 2)
        self.assertEqual(captured["request"].filters["partType"], "table")
        self.assertEqual(captured["request"].filters["sourceType"], "pdf")
        self.assertEqual(captured["request"].filters["expired"], "false")
        self.assertTrue(response.json()["metadata"]["retrieval"]["debug"]["enabled"])

    def test_rag_retrieve_rejects_invalid_retrieval_preset_at_gateway(self):
        with TestClient(app) as client:
            response = client.post(
                "/api/rag/retrieve",
                json={
                    "query": "RAG 是什么？",
                    "retrievalPreset": "unknown",
                },
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("retrievalPreset", response.text)

    def test_rag_retrieve_graph_is_reserved_warning(self):
        with TestClient(app) as client:
            with mock.patch("rag_app.api.get_collection", return_value=FakeCollection()):
                with mock.patch(
                    "rag_app.api.retrieve_contexts",
                    return_value=[
                        {"source": "a.md · A · chunk 1", "source_path": "knowledge/a.md", "text": "A"}
                    ],
                ):
                    response = client.post(
                        "/api/rag/retrieve",
                        json={"query": "A 是什么？", "retrieval": {"graphRag": True}},
                    )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["graphEvidence"], [])
        self.assertEqual(payload["warnings"][0]["code"], "graph_retrieval_not_implemented")

    def test_rag_retrieve_rejects_context_limit_larger_than_top_k(self):
        with TestClient(app) as client:
            response = client.post(
                "/api/rag/retrieve",
                json={
                    "query": "RAG 是什么？",
                    "retrieval": {
                        "topK": 2,
                        "contextLimit": 3,
                    },
                },
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("contextLimit must be less than or equal to topK", response.text)

    def test_chat_rejects_context_limit_larger_than_top_k(self):
        with TestClient(app) as client:
            response = client.post(
                "/api/chat",
                json={
                    "question": "RAG 是什么？",
                    "settings": {
                        "topK": 2,
                        "contextLimit": 3,
                    },
                },
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("contextLimit must be less than or equal to topK", response.text)

    def test_chat_returns_frontend_contract(self):
        with TestClient(app) as client:
            with mock.patch("rag_app.api.get_collection", return_value=FakeCollection()):
                with mock.patch(
                    "rag_app.api.retrieve_contexts",
                    return_value=[
                        {
                            "source": "example.md · RAG 入门示例 · chunk 1",
                            "source_path": "knowledge/example.md",
                            "title": "RAG 入门示例",
                            "chunk_index": 1,
                            "text": "RAG 是检索增强生成。",
                        }
                    ],
                ):
                    with mock.patch("rag_app.api.generate_answer", return_value="RAG 是检索增强生成。"):
                        with mock.patch("rag_app.api.deepseek_config", return_value=object()):
                            response = client.post(
                                "/api/chat",
                                json={
                                    "question": "RAG 是什么？",
                                    "settings": {
                                        "topK": 6,
                                        "contextLimit": 4,
                                        "maxContextChars": 4000,
                                        "hybrid": True,
                                        "rerank": False,
                                        "queryRewrite": True,
                                        "graphRag": False,
                                    },
                                },
                            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["answer"], "RAG 是检索增强生成。")
        self.assertEqual(payload["sources"][0]["sourcePath"], "knowledge/example.md")
        self.assertEqual(payload["metadata"]["topK"], 6)
        self.assertFalse(payload["metadata"]["rerank"])

    def test_chat_returns_only_the_most_relevant_source(self):
        with TestClient(app) as client:
            with mock.patch("rag_app.api.get_collection", return_value=FakeCollection()):
                with mock.patch(
                    "rag_app.api.retrieve_contexts",
                    return_value=[
                        {
                            "source": "first.md · 最相关 · chunk 1",
                            "source_path": "knowledge/first.md",
                            "title": "最相关",
                            "chunk_index": 1,
                            "score": 0.92,
                            "text": "最相关答案。",
                        },
                        {
                            "source": "second.md · 次相关 · chunk 1",
                            "source_path": "knowledge/second.md",
                            "title": "次相关",
                            "chunk_index": 1,
                            "score": 0.81,
                            "text": "次相关答案。",
                        },
                    ],
                ):
                    with mock.patch("rag_app.api.generate_answer", return_value="答案。"):
                        with mock.patch("rag_app.api.deepseek_config", return_value=object()):
                            response = client.post(
                                "/api/chat",
                                json={
                                    "question": "答案在哪？",
                                    "settings": {
                                        "topK": 6,
                                        "contextLimit": 4,
                                        "maxContextChars": 4000,
                                        "hybrid": True,
                                        "rerank": True,
                                        "queryRewrite": True,
                                        "graphRag": False,
                                    },
                                },
                            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(len(payload["sources"]), 1)
        self.assertEqual(payload["sources"][0]["sourcePath"], "knowledge/first.md")

    def test_chat_stream_returns_metadata_delta_and_done_events(self):
        with TestClient(app) as client:
            with mock.patch("rag_app.api.get_collection", return_value=FakeCollection()):
                with mock.patch(
                    "rag_app.api.retrieve_contexts",
                    return_value=[
                        {
                            "source": "example.md · RAG 入门示例 · chunk 1",
                            "source_path": "knowledge/example.md",
                            "title": "RAG 入门示例",
                            "chunk_index": 1,
                            "text": "RAG 是检索增强生成。",
                        }
                    ],
                ):
                    with mock.patch("rag_app.api.generate_answer_stream", return_value=iter(["RAG ", "是检索增强生成。"])):
                        with mock.patch("rag_app.api.deepseek_config", return_value=object()):
                            with client.stream(
                                "POST",
                                "/api/chat/stream",
                                json={
                                    "question": "RAG 是什么？",
                                    "settings": {
                                        "topK": 6,
                                        "contextLimit": 4,
                                        "maxContextChars": 4000,
                                        "hybrid": True,
                                        "rerank": False,
                                        "queryRewrite": True,
                                        "graphRag": False,
                                    },
                                },
                            ) as response:
                                lines = [
                                    json.loads(line.removeprefix("data: "))
                                    for line in response.iter_lines()
                                    if line.startswith("data: ")
                                ]

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"].split(";")[0], "text/event-stream")
        self.assertEqual(response.headers["cache-control"], "no-cache")
        self.assertEqual(response.headers["x-accel-buffering"], "no")
        self.assertEqual([line["type"] for line in lines], ["metadata", "delta", "delta", "done"])
        self.assertEqual(lines[0]["sources"][0]["sourcePath"], "knowledge/example.md")
        self.assertEqual(lines[1]["content"], "RAG ")
        self.assertEqual(lines[2]["content"], "是检索增强生成。")

    def test_chat_stream_metadata_returns_only_the_most_relevant_source(self):
        with TestClient(app) as client:
            with mock.patch("rag_app.api.get_collection", return_value=FakeCollection()):
                with mock.patch(
                    "rag_app.api.retrieve_contexts",
                    return_value=[
                        {
                            "source": "first.md · 最相关 · chunk 1",
                            "source_path": "knowledge/first.md",
                            "title": "最相关",
                            "chunk_index": 1,
                            "score": 0.92,
                            "text": "最相关答案。",
                        },
                        {
                            "source": "second.md · 次相关 · chunk 1",
                            "source_path": "knowledge/second.md",
                            "title": "次相关",
                            "chunk_index": 1,
                            "score": 0.81,
                            "text": "次相关答案。",
                        },
                    ],
                ):
                    with mock.patch("rag_app.api.generate_answer_stream", return_value=iter(["答案。"])):
                        with mock.patch("rag_app.api.deepseek_config", return_value=object()):
                            with client.stream(
                                "POST",
                                "/api/chat/stream",
                                json={
                                    "question": "答案在哪？",
                                    "settings": {
                                        "topK": 6,
                                        "contextLimit": 4,
                                        "maxContextChars": 4000,
                                        "hybrid": True,
                                        "rerank": True,
                                        "queryRewrite": True,
                                        "graphRag": False,
                                    },
                                },
                            ) as response:
                                lines = [
                                    json.loads(line.removeprefix("data: "))
                                    for line in response.iter_lines()
                                    if line.startswith("data: ")
                                ]

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(lines[0]["sources"]), 1)
        self.assertEqual(lines[0]["sources"][0]["sourcePath"], "knowledge/first.md")

    def test_upload_rejects_unsupported_files(self):
        with TestClient(app) as client:
            response = client.post(
                "/api/documents/upload",
                files={"file": ("notes.exe", b"binary", "application/octet-stream")},
            )

        self.assertEqual(response.status_code, 400)

    def test_upload_accepts_pdf_files(self):
        with TemporaryDirectory() as directory:
            with TestClient(app) as client:
                with mock.patch("rag_app.api.KNOWLEDGE_DIR", Path(directory)):
                    with mock.patch("ingest.main") as ingest_main:
                        with mock.patch("rag_app.api._manifest_chunk_counts", return_value={"knowledge/manual.pdf": 2}):
                            response = client.post(
                                "/api/documents/upload",
                                files={"file": ("manual.pdf", b"%PDF fake", "application/pdf")},
                            )

            self.assertEqual(response.status_code, 200)
            self.assertEqual((Path(directory) / "manual.pdf").read_bytes(), b"%PDF fake")
            payload = response.json()
            self.assertEqual(payload["sourcePath"], "knowledge/manual.pdf")
            self.assertEqual(payload["type"], "pdf")
            self.assertEqual(payload["chunks"], 2)
            ingest_main.assert_called_once_with()

    def test_upload_accepts_video_files(self):
        with TemporaryDirectory() as directory:
            with TestClient(app) as client:
                with mock.patch("rag_app.api.KNOWLEDGE_DIR", Path(directory)):
                    with mock.patch("ingest.main") as ingest_main:
                        with mock.patch("rag_app.api._manifest_chunk_counts", return_value={"knowledge/demo.mp4": 1}):
                            response = client.post(
                                "/api/documents/upload",
                                files={"file": ("demo.mp4", b"video bytes", "video/mp4")},
                            )

            self.assertEqual(response.status_code, 200)
            self.assertEqual((Path(directory) / "demo.mp4").read_bytes(), b"video bytes")
            payload = response.json()
            self.assertEqual(payload["sourcePath"], "knowledge/demo.mp4")
            self.assertEqual(payload["type"], "video")
            ingest_main.assert_called_once_with()

    def test_upload_writes_supported_file_to_knowledge_dir(self):
        with TemporaryDirectory() as directory:
            with TestClient(app) as client:
                with mock.patch("rag_app.api.KNOWLEDGE_DIR", Path(directory)):
                    with mock.patch("ingest.main") as ingest_main:
                        with mock.patch("rag_app.api._manifest_chunk_counts", return_value={"knowledge/notes.md": 2}):
                            response = client.post(
                                "/api/documents/upload",
                                files={"file": ("notes.md", b"# Notes", "text/markdown")},
                            )

            self.assertEqual(response.status_code, 200)
            self.assertEqual((Path(directory) / "notes.md").read_text(), "# Notes")
            payload = response.json()
            self.assertEqual(payload["sourcePath"], "knowledge/notes.md")
            self.assertEqual(payload["status"], "indexed")
            self.assertEqual(payload["chunks"], 2)
            ingest_main.assert_called_once_with()

    def test_upload_accepts_image_files(self):
        with TemporaryDirectory() as directory:
            with TestClient(app) as client:
                with mock.patch("rag_app.api.KNOWLEDGE_DIR", Path(directory)):
                    with mock.patch("ingest.main") as ingest_main:
                        with mock.patch("rag_app.api._manifest_chunk_counts", return_value={"knowledge/diagram.png": 1}):
                            response = client.post(
                                "/api/documents/upload",
                                files={"file": ("diagram.png", b"\x89PNG\r\n\x1a\n", "image/png")},
                            )

            self.assertEqual(response.status_code, 200)
            self.assertEqual((Path(directory) / "diagram.png").read_bytes(), b"\x89PNG\r\n\x1a\n")
            payload = response.json()
            self.assertEqual(payload["sourcePath"], "knowledge/diagram.png")
            self.assertEqual(payload["type"], "image")
            self.assertEqual(payload["status"], "indexed")
            ingest_main.assert_called_once_with()

    def test_documents_marks_files_missing_from_manifest_as_pending(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "new.md"
            source.write_text("# New")
            with TestClient(app) as client:
                with mock.patch("rag_app.api.KNOWLEDGE_DIR", Path(directory)):
                    with mock.patch("rag_app.api._manifest_chunk_counts", return_value={}):
                        response = client.get("/api/documents")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload[0]["status"], "pending")
        self.assertEqual(payload[0]["chunks"], 0)

    def test_document_preview_returns_supported_file_content(self):
        with TemporaryDirectory() as directory:
            knowledge_dir = Path(directory)
            source = knowledge_dir / "notes.md"
            source.write_text("# Notes\n\nPreview me.")
            with TestClient(app) as client:
                with mock.patch("rag_app.api.KNOWLEDGE_DIR", knowledge_dir):
                    response = client.get("/api/documents/knowledge/notes.md/preview")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["name"], "notes.md")
        self.assertEqual(payload["sourcePath"], "knowledge/notes.md")
        self.assertEqual(payload["type"], "markdown")
        self.assertEqual(payload["content"], "# Notes\n\nPreview me.")

    def test_document_preview_returns_image_url_and_description(self):
        with TemporaryDirectory() as directory:
            knowledge_dir = Path(directory)
            source = knowledge_dir / "diagram.png"
            source.write_bytes(b"\x89PNG\r\n\x1a\n")
            with TestClient(app) as client:
                with mock.patch("rag_app.api.KNOWLEDGE_DIR", knowledge_dir):
                    with mock.patch(
                        "rag_app.api.load_documents",
                        return_value=[],
                    ):
                        response = client.get("/api/documents/knowledge/diagram.png/preview")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["name"], "diagram.png")
        self.assertEqual(payload["sourcePath"], "knowledge/diagram.png")
        self.assertEqual(payload["type"], "image")
        self.assertEqual(payload["imageUrl"], "/api/documents/knowledge/diagram.png/raw")
        self.assertIn("图片已上传", payload["content"])

    def test_document_raw_returns_image_file(self):
        with TemporaryDirectory() as directory:
            knowledge_dir = Path(directory)
            source = knowledge_dir / "diagram.png"
            source.write_bytes(b"\x89PNG\r\n\x1a\n")
            with TestClient(app) as client:
                with mock.patch("rag_app.api.KNOWLEDGE_DIR", knowledge_dir):
                    response = client.get("/api/documents/knowledge/diagram.png/raw")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"\x89PNG\r\n\x1a\n")

    def test_document_preview_rejects_paths_outside_knowledge_dir(self):
        with TestClient(app) as client:
            response = client.get("/api/documents/knowledge/%2E%2E/.env/preview")

        self.assertEqual(response.status_code, 400)

    def test_delete_document_removes_file_and_index_chunks(self):
        with TemporaryDirectory() as directory:
            knowledge_dir = Path(directory)
            source = knowledge_dir / "notes.md"
            source.write_text("# Notes")
            collection = FakeCollection()
            with TestClient(app) as client:
                with mock.patch("rag_app.api.KNOWLEDGE_DIR", knowledge_dir):
                    with mock.patch("rag_app.api.get_collection", return_value=collection):
                        response = client.delete("/api/documents/knowledge/notes.md")

            self.assertEqual(response.status_code, 200)
            self.assertFalse(source.exists())
            self.assertEqual(collection.deleted_where, {"source_path": "knowledge/notes.md"})

    def test_delete_document_rejects_paths_outside_knowledge_dir(self):
        with TestClient(app) as client:
            response = client.delete("/api/documents/knowledge/%2E%2E/.env")

        self.assertEqual(response.status_code, 400)

    def test_conversation_api_saves_lists_reads_and_deletes_messages(self):
        fake_store = mock.Mock()
        fake_store.save_conversation.return_value = {
            "id": "conversation-1",
            "title": "RAG 是什么？",
            "updatedAt": "2026-05-29T10:00:01.000Z",
            "messages": [
                {
                    "id": "user-1",
                    "role": "user",
                    "content": "RAG 是什么？",
                    "createdAt": "2026-05-29T10:00:00.000Z",
                    "status": "complete",
                }
            ],
        }
        fake_store.list_conversations.return_value = [
            {
                "id": "conversation-1",
                "title": "RAG 是什么？",
                "updatedAt": "2026-05-29T10:00:01.000Z",
                "messageCount": 1,
            }
        ]
        fake_store.get_conversation.return_value = fake_store.save_conversation.return_value

        with TestClient(app) as client:
            with mock.patch("rag_app.api.conversation_store", return_value=fake_store):
                save_response = client.post(
                    "/api/conversations",
                    json={
                        "id": "conversation-1",
                        "title": "RAG 是什么？",
                        "messages": [
                            {
                                "id": "user-1",
                                "role": "user",
                                "content": "RAG 是什么？",
                                "createdAt": "2026-05-29T10:00:00.000Z",
                                "status": "complete",
                            }
                        ],
                    },
                )
                list_response = client.get("/api/conversations")
                get_response = client.get("/api/conversations/conversation-1")
                delete_response = client.delete("/api/conversations/conversation-1")

        self.assertEqual(save_response.status_code, 200)
        self.assertEqual(save_response.json()["messages"][0]["content"], "RAG 是什么？")
        self.assertEqual(list_response.json()[0]["messageCount"], 1)
        self.assertEqual(get_response.json()["id"], "conversation-1")
        self.assertEqual(delete_response.status_code, 204)
        fake_store.delete_conversation.assert_called_once_with("conversation-1")


if __name__ == "__main__":
    unittest.main()
