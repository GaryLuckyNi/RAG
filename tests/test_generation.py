import unittest

from rag_app.generation import deepseek_config


class GenerationTest(unittest.TestCase):
    def test_deepseek_config_reads_defaults_and_env(self):
        config = deepseek_config({"DEEPSEEK_API_KEY": "key"})

        self.assertEqual(config.api_key, "key")
        self.assertEqual(config.base_url, "https://api.deepseek.com")
        self.assertEqual(config.model, "deepseek-chat")

    def test_deepseek_config_requires_api_key(self):
        with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
            deepseek_config({})


if __name__ == "__main__":
    unittest.main()
