import tempfile
import unittest
from pathlib import Path

from rag_app.document_parts import DocumentPart, load_document_parts, render_document_part_text


class DocumentPartsTest(unittest.TestCase):
    def test_loads_text_html_and_image_as_document_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.md").write_text("# Alpha", encoding="utf-8")
            (root / "b.html").write_text("<h1>Beta</h1><p>HTML body</p>", encoding="utf-8")
            (root / "diagram.png").write_bytes(b"image bytes")
            (root / "diagram.png.txt").write_text("展示 RAG 架构图。", encoding="utf-8")

            parts = load_document_parts(root)

        self.assertEqual([part.source.name for part in parts], ["a.md", "b.html", "diagram.png"])
        self.assertEqual([part.kind for part in parts], ["text", "text", "image"])
        self.assertEqual(parts[0].metadata["source_type"], "markdown")
        self.assertEqual(parts[1].metadata["source_type"], "html")
        self.assertEqual(parts[2].metadata["media_type"], "image")

    def test_sidecar_is_not_loaded_as_separate_text_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "diagram.png").write_bytes(b"image bytes")
            (root / "diagram.png.md").write_text("图片说明。", encoding="utf-8")

            parts = load_document_parts(root)

        self.assertEqual([part.source.name for part in parts], ["diagram.png"])

    def test_render_text_part_returns_text_without_media_wrapper(self):
        part = DocumentPart(
            source=Path("knowledge/a.md"),
            kind="text",
            text="# Alpha",
            metadata={"source_type": "markdown"},
        )

        self.assertEqual(render_document_part_text(part), "# Alpha")

    def test_markdown_table_and_code_become_structured_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "guide.md").write_text(
                "# 指南\n\n正文介绍。\n\n"
                "| 名称 | 说明 |\n| --- | --- |\n| RAG | 检索增强生成 |\n\n"
                "```python\nprint('rag')\n```\n\n结尾。",
                encoding="utf-8",
            )

            parts = load_document_parts(root)

        self.assertEqual([part.kind for part in parts], ["text", "table", "code"])
        self.assertIn("正文介绍。", parts[0].text)
        self.assertIn("结尾。", parts[0].text)
        self.assertNotIn("| RAG |", parts[0].text)
        self.assertNotIn("print('rag')", parts[0].text)
        self.assertEqual(parts[1].metadata["source_type"], "markdown")
        self.assertEqual(parts[1].metadata["table_index"], "1")
        self.assertIn("| RAG | 检索增强生成 |", parts[1].text)
        self.assertEqual(parts[2].metadata["language"], "python")
        self.assertIn("print('rag')", parts[2].text)

    def test_html_table_and_code_become_structured_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "page.html").write_text(
                "<h1>指南</h1><p>正文介绍。</p>"
                "<table><tr><th>名称</th><th>说明</th></tr><tr><td>RAG</td><td>检索增强生成</td></tr></table>"
                "<pre><code class='language-python'>print('rag')</code></pre>"
                "<p>结尾。</p>",
                encoding="utf-8",
            )

            parts = load_document_parts(root)

        self.assertEqual([part.kind for part in parts], ["text", "table", "code"])
        self.assertIn("正文介绍。", parts[0].text)
        self.assertIn("结尾。", parts[0].text)
        self.assertNotIn("检索增强生成", parts[0].text)
        self.assertNotIn("print('rag')", parts[0].text)
        self.assertEqual(parts[1].metadata["source_type"], "html")
        self.assertIn("名称 | 说明", parts[1].text)
        self.assertIn("RAG | 检索增强生成", parts[1].text)
        self.assertEqual(parts[2].metadata["language"], "python")

    def test_render_image_part_uses_existing_image_renderer(self):
        part = DocumentPart(
            source=Path("knowledge/diagram.png"),
            kind="image",
            text="展示 RAG 架构图。",
            metadata={"media_type": "image", "sidecar_path": "knowledge/diagram.png.txt"},
        )

        rendered = render_document_part_text(part)

        self.assertIn("Image file: knowledge/diagram.png", rendered)
        self.assertIn("展示 RAG 架构图。", rendered)

    def test_loads_pdf_pages_as_document_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "manual.pdf"
            pdf_path.write_bytes(b"%PDF fake")

            parts = load_document_parts(
                root,
                extract_pdf_pages=lambda path: [
                    (1, "第一页内容"),
                    (2, ""),
                    (3, "第三页内容"),
                ],
            )

        self.assertEqual([part.kind for part in parts], ["pdf_page", "pdf_page"])
        self.assertEqual([part.metadata["page_number"] for part in parts], ["1", "3"])
        self.assertEqual([part.metadata["source_type"] for part in parts], ["pdf", "pdf"])

    def test_pdf_text_with_explicit_table_and_code_markers_becomes_structured_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "manual.pdf"
            pdf_path.write_bytes(b"%PDF fake")

            parts = load_document_parts(
                root,
                extract_pdf_pages=lambda path: [
                    (
                        2,
                        "正文。\n\n"
                        "| 名称 | 说明 |\n| --- | --- |\n| RAG | 检索增强生成 |\n\n"
                        "```python\nprint('rag')\n```",
                    ),
                ],
            )

        self.assertEqual([part.kind for part in parts], ["pdf_page", "table", "code"])
        self.assertEqual([part.metadata["page_number"] for part in parts], ["2", "2", "2"])
        self.assertNotIn("| RAG |", parts[0].text)
        self.assertEqual(parts[1].metadata["source_type"], "pdf")
        self.assertIn("| RAG | 检索增强生成 |", parts[1].text)
        self.assertEqual(parts[2].metadata["language"], "python")

    def test_render_pdf_page_part_includes_file_and_page(self):
        part = DocumentPart(
            source=Path("knowledge/manual.pdf"),
            kind="pdf_page",
            text="第三页内容",
            metadata={"source_type": "pdf", "page_number": "3"},
        )

        rendered = render_document_part_text(part)

        self.assertIn("PDF file: knowledge/manual.pdf", rendered)
        self.assertIn("Page: 3", rendered)
        self.assertIn("第三页内容", rendered)

    def test_render_table_and_code_parts_include_structure_context(self):
        table_part = DocumentPart(
            source=Path("knowledge/guide.md"),
            kind="table",
            text="| 名称 | 说明 |\n| RAG | 检索增强生成 |",
            metadata={"source_type": "markdown", "table_index": "1"},
        )
        code_part = DocumentPart(
            source=Path("knowledge/guide.md"),
            kind="code",
            text="print('rag')",
            metadata={"source_type": "markdown", "code_index": "1", "language": "python"},
        )

        self.assertIn("Table file: knowledge/guide.md", render_document_part_text(table_part))
        self.assertIn("Code language: python", render_document_part_text(code_part))

    def test_loads_video_transcript_sidecar_as_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "demo.mp4").write_bytes(b"video bytes")
            (root / "demo.mp4.txt").write_text(
                "00:00 介绍 RAG 架构\n01:23 讲解 rerank\n普通补充说明",
                encoding="utf-8",
            )

            parts = load_document_parts(root)

        self.assertEqual([part.kind for part in parts], ["video_transcript", "video_transcript", "video_transcript"])
        self.assertEqual(parts[0].metadata["start_time"], "00:00")
        self.assertEqual(parts[1].metadata["start_time"], "01:23")
        self.assertEqual(parts[2].metadata["start_time"], "")
        self.assertEqual(parts[0].metadata["transcript_path"], str(root / "demo.mp4.txt"))

    def test_video_without_transcript_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "demo.mp4").write_bytes(b"video bytes")

            parts = load_document_parts(root)

        self.assertEqual(parts, [])

    def test_render_video_transcript_includes_timestamp(self):
        part = DocumentPart(
            source=Path("knowledge/demo.mp4"),
            kind="video_transcript",
            text="讲解 rerank",
            metadata={"source_type": "video", "start_time": "01:23", "transcript_path": "knowledge/demo.mp4.txt"},
        )

        rendered = render_document_part_text(part)

        self.assertIn("Video file: knowledge/demo.mp4", rendered)
        self.assertIn("Time: 01:23", rendered)
        self.assertIn("讲解 rerank", rendered)

    def test_markdown_embedded_image_becomes_image_part_without_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "guide.md").write_text(
                "# 指南\n\n下面是 RAG 架构图。\n\n![RAG 架构图](architecture.png)\n\n继续说明。",
                encoding="utf-8",
            )
            (root / "architecture.png").write_bytes(b"image bytes")

            parts = load_document_parts(root)

        self.assertEqual([part.kind for part in parts], ["text", "image"])
        self.assertEqual(parts[1].source.name, "architecture.png")
        self.assertEqual(parts[1].metadata["embedded_in"], str(root / "guide.md"))
        self.assertEqual(parts[1].metadata["alt_text"], "RAG 架构图")
        self.assertIn("RAG 架构图", parts[1].text)
        self.assertIn("下面是 RAG 架构图。", parts[1].text)

    def test_html_embedded_image_uses_alt_text_and_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "page.html").write_text(
                "<h1>架构</h1><p>下面展示检索服务。</p><img src='diagram.png' alt='检索服务架构图'>",
                encoding="utf-8",
            )
            (root / "diagram.png").write_bytes(b"image bytes")

            parts = load_document_parts(root)

        self.assertEqual([part.kind for part in parts], ["text", "image"])
        self.assertEqual(parts[1].metadata["embedded_in"], str(root / "page.html"))
        self.assertEqual(parts[1].metadata["alt_text"], "检索服务架构图")
        self.assertIn("检索服务架构图", parts[1].text)


if __name__ == "__main__":
    unittest.main()
