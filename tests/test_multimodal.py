import tempfile
import unittest
from pathlib import Path

from rag_app.multimodal import (
    DocumentPart,
    load_image_part,
    media_suffixes,
    render_image_part_text,
    sidecar_candidates,
)


class MultimodalTest(unittest.TestCase):
    def test_media_suffixes_include_common_image_formats(self):
        self.assertEqual(media_suffixes(), {".png", ".jpg", ".jpeg", ".webp"})

    def test_sidecar_candidates_prefers_full_image_name_then_stem(self):
        path = Path("knowledge/chart.png")

        self.assertEqual(
            sidecar_candidates(path),
            [
                Path("knowledge/chart.png.txt"),
                Path("knowledge/chart.png.md"),
                Path("knowledge/chart.txt"),
                Path("knowledge/chart.md"),
            ],
        )

    def test_load_image_part_returns_none_without_sidecar(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "diagram.png"
            image_path.write_bytes(b"not really an image")

            self.assertIsNone(load_image_part(image_path))

    def test_load_image_part_uses_description_function_when_sidecar_is_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "diagram.png"
            image_path.write_bytes(b"not really an image")

            part = load_image_part(image_path, describe_image=lambda path: f"模型描述: {path.name}")

        self.assertEqual(
            part,
            DocumentPart(
                source=image_path,
                kind="image",
                text="模型描述: diagram.png",
                metadata={"media_type": "image", "description_provider": "deepseek-compatible-vision"},
            ),
        )

    def test_load_image_part_uses_sidecar_description(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "diagram.png"
            image_path.write_bytes(b"not really an image")
            (Path(tmpdir) / "diagram.png.md").write_text("# 架构图\n\n展示 RAG 流程。", encoding="utf-8")

            part = load_image_part(image_path)

        self.assertEqual(
            part,
            DocumentPart(
                source=image_path,
                kind="image",
                text="# 架构图\n\n展示 RAG 流程。",
                metadata={"media_type": "image", "sidecar_path": f"{image_path}.md"},
            ),
        )

    def test_load_image_part_prefers_sidecar_over_generated_description(self):
        def fail_if_called(path):
            raise AssertionError(f"should not describe {path}")

        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "diagram.png"
            image_path.write_bytes(b"not really an image")
            (Path(tmpdir) / "diagram.png.txt").write_text("人工描述优先。", encoding="utf-8")

            part = load_image_part(image_path, describe_image=fail_if_called)

        self.assertEqual(part.text, "人工描述优先。")
        self.assertIn("sidecar_path", part.metadata)

    def test_render_image_part_text_is_explicit_about_sidecar_description(self):
        part = DocumentPart(
            source=Path("knowledge/diagram.png"),
            kind="image",
            text="展示 RAG 流程。",
            metadata={"media_type": "image", "sidecar_path": "knowledge/diagram.png.txt"},
        )

        rendered = render_image_part_text(part)

        self.assertIn("Image file: knowledge/diagram.png", rendered)
        self.assertIn("Sidecar description: knowledge/diagram.png.txt", rendered)
        self.assertIn("This text is a human or tool supplied description, not direct pixel understanding.", rendered)
        self.assertIn("展示 RAG 流程。", rendered)

    def test_render_image_part_text_marks_generated_description_provider(self):
        part = DocumentPart(
            source=Path("knowledge/diagram.png"),
            kind="image",
            text="模型生成的图像描述。",
            metadata={"media_type": "image", "description_provider": "deepseek-compatible-vision"},
        )

        rendered = render_image_part_text(part)

        self.assertIn("Generated description provider: deepseek-compatible-vision", rendered)
        self.assertIn("This text is a human or tool supplied description, not direct pixel understanding.", rendered)
        self.assertIn("模型生成的图像描述。", rendered)


if __name__ == "__main__":
    unittest.main()
