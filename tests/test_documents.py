import tempfile
import unittest
from pathlib import Path

from rag_app.documents import load_documents


class LoadDocumentsTest(unittest.TestCase):
    def test_loads_supported_document_files_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.md").write_text("# Alpha", encoding="utf-8")
            (root / "b.txt").write_text("Beta", encoding="utf-8")
            (root / "c.html").write_text("<h1>Gamma</h1><p>HTML body</p>", encoding="utf-8")
            (root / "ignore.pdf").write_text("Nope", encoding="utf-8")

            documents = load_documents(root)

        self.assertEqual([doc.source.name for doc in documents], ["a.md", "b.txt", "c.html"])
        self.assertEqual([doc.text for doc in documents], ["# Alpha", "Beta", "Gamma\nHTML body"])

    def test_loads_image_with_sidecar_description_as_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "diagram.png").write_bytes(b"image bytes")
            (root / "diagram.png.txt").write_text("展示 RAG 架构图。", encoding="utf-8")

            documents = load_documents(root)

        self.assertEqual([doc.source.name for doc in documents], ["diagram.png"])
        self.assertIn("Image file:", documents[0].text)
        self.assertIn("展示 RAG 架构图。", documents[0].text)

    def test_skips_image_without_sidecar_description(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "diagram.png").write_bytes(b"image bytes")

            documents = load_documents(root)

        self.assertEqual(documents, [])

    def test_loads_image_with_generated_description_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "diagram.png").write_bytes(b"image bytes")

            documents = load_documents(root, describe_image=lambda path: f"视觉模型描述 {path.name}")

        self.assertEqual([doc.source.name for doc in documents], ["diagram.png"])
        self.assertIn("Generated description provider: deepseek-compatible-vision", documents[0].text)
        self.assertIn("视觉模型描述 diagram.png", documents[0].text)

    def test_loads_pdf_pages_as_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manual.pdf").write_bytes(b"%PDF fake")

            documents = load_documents(
                root,
                extract_pdf_pages=lambda path: [(1, "第一页内容"), (2, "第二页内容")],
            )

        self.assertEqual([doc.source.name for doc in documents], ["manual.pdf", "manual.pdf"])
        self.assertIn("Page: 1", documents[0].text)
        self.assertIn("第一页内容", documents[0].text)

    def test_returns_empty_list_when_directory_does_not_exist(self):
        documents = load_documents(Path("missing-docs-directory"))

        self.assertEqual(documents, [])


if __name__ == "__main__":
    unittest.main()
