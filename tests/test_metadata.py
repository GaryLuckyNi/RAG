import unittest
from pathlib import Path

from rag_app.document_parts import DocumentPart
from rag_app.metadata import build_chunk_metadata, build_part_chunk_metadata, readable_source, title_from_markdown


class MetadataTest(unittest.TestCase):
    def test_title_from_markdown_uses_first_h1(self):
        self.assertEqual(title_from_markdown("# RAG 入门\n\ncontent"), "RAG 入门")

    def test_title_from_markdown_falls_back_to_file_stem(self):
        self.assertEqual(title_from_markdown("plain text", Path("knowledge/notes.md")), "notes")

    def test_build_chunk_metadata_includes_production_fields(self):
        metadata = build_chunk_metadata(
            source=Path("knowledge/example.md"),
            text="# RAG 入门\n\nRAG content",
            chunk_index=2,
        )

        self.assertEqual(metadata["source_path"], "knowledge/example.md")
        self.assertEqual(metadata["source_name"], "example.md")
        self.assertEqual(metadata["title"], "RAG 入门")
        self.assertEqual(metadata["chunk_index"], 2)
        self.assertEqual(metadata["citation"], "example.md · RAG 入门 · chunk 2")
        self.assertEqual(metadata["visibility"], "public")
        self.assertEqual(metadata["doc_type"], "knowledge")

    def test_build_part_chunk_metadata_includes_pdf_page(self):
        part = DocumentPart(
            source=Path("knowledge/manual.pdf"),
            kind="pdf_page",
            text="第三页内容",
            metadata={"source_type": "pdf", "page_number": "3"},
        )

        metadata = build_part_chunk_metadata(part, chunk_index=2)

        self.assertEqual(metadata["source_path"], "knowledge/manual.pdf")
        self.assertEqual(metadata["part_type"], "pdf_page")
        self.assertEqual(metadata["page_number"], "3")
        self.assertEqual(metadata["citation"], "manual.pdf · page 3 · chunk 2")

    def test_build_part_chunk_metadata_includes_video_timestamp(self):
        part = DocumentPart(
            source=Path("knowledge/demo.mp4"),
            kind="video_transcript",
            text="讲解 rerank",
            metadata={"source_type": "video", "start_time": "01:23", "segment_index": "2"},
        )

        metadata = build_part_chunk_metadata(part, chunk_index=1)

        self.assertEqual(metadata["part_type"], "video_transcript")
        self.assertEqual(metadata["start_time"], "01:23")
        self.assertEqual(metadata["segment_index"], "2")
        self.assertEqual(metadata["citation"], "demo.mp4 · 01:23 · chunk 1")

    def test_build_part_chunk_metadata_includes_image_metadata(self):
        part = DocumentPart(
            source=Path("knowledge/architecture.png"),
            kind="image",
            text="图片说明",
            metadata={"media_type": "image", "embedded_in": "knowledge/guide.md", "alt_text": "架构图"},
        )

        metadata = build_part_chunk_metadata(part, chunk_index=1)

        self.assertEqual(metadata["part_type"], "image")
        self.assertEqual(metadata["media_type"], "image")
        self.assertEqual(metadata["embedded_in"], "knowledge/guide.md")
        self.assertEqual(metadata["alt_text"], "架构图")

    def test_build_part_chunk_metadata_includes_table_index(self):
        part = DocumentPart(
            source=Path("knowledge/guide.md"),
            kind="table",
            text="名称 | 说明\nRAG | 检索增强生成",
            metadata={"source_type": "markdown", "table_index": "1"},
        )

        metadata = build_part_chunk_metadata(part, chunk_index=1)

        self.assertEqual(metadata["part_type"], "table")
        self.assertEqual(metadata["table_index"], "1")
        self.assertEqual(metadata["citation"], "guide.md · table 1 · chunk 1")

    def test_build_part_chunk_metadata_includes_code_language(self):
        part = DocumentPart(
            source=Path("knowledge/guide.md"),
            kind="code",
            text="print('rag')",
            metadata={"source_type": "markdown", "code_index": "2", "language": "python"},
        )

        metadata = build_part_chunk_metadata(part, chunk_index=1)

        self.assertEqual(metadata["part_type"], "code")
        self.assertEqual(metadata["language"], "python")
        self.assertEqual(metadata["citation"], "guide.md · code 2 · chunk 1")

    def test_readable_source_prefers_citation(self):
        self.assertEqual(
            readable_source({"citation": "example.md · RAG 入门 · chunk 2"}),
            "example.md · RAG 入门 · chunk 2",
        )


if __name__ == "__main__":
    unittest.main()
