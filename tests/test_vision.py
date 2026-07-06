import base64
import tempfile
import unittest
from pathlib import Path

from rag_app.vision import image_data_url, vision_config


class VisionConfigTest(unittest.TestCase):
    def test_disabled_by_default(self):
        config = vision_config({})

        self.assertFalse(config.enabled)

    def test_enables_deepseek_compatible_vision_when_configured(self):
        config = vision_config(
            {
                "RAG_ENABLE_IMAGE_DESCRIPTION": "true",
                "DEEPSEEK_VISION_BASE_URL": "http://127.0.0.1:8000/v1",
                "DEEPSEEK_VISION_API_KEY": "local-token",
            }
        )

        self.assertTrue(config.enabled)
        self.assertEqual(config.base_url, "http://127.0.0.1:8000/v1")
        self.assertEqual(config.api_key, "local-token")
        self.assertEqual(config.model, "deepseek-vl2")

    def test_uses_deepseek_api_key_as_vision_key_fallback(self):
        config = vision_config(
            {
                "RAG_ENABLE_IMAGE_DESCRIPTION": "yes",
                "DEEPSEEK_VISION_BASE_URL": "http://127.0.0.1:8000/v1",
                "DEEPSEEK_API_KEY": "shared-token",
            }
        )

        self.assertTrue(config.enabled)
        self.assertEqual(config.api_key, "shared-token")

    def test_data_url_uses_image_mime_type_and_base64_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "diagram.png"
            image_path.write_bytes(b"image bytes")

            url = image_data_url(image_path)

        encoded = base64.b64encode(b"image bytes").decode("ascii")
        self.assertEqual(url, f"data:image/png;base64,{encoded}")


if __name__ == "__main__":
    unittest.main()
