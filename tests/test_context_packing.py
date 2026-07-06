import unittest

from rag_app.context_packing import pack_contexts, packing_config


class ContextPackingTest(unittest.TestCase):
    def test_packing_config_defaults(self):
        config = packing_config({})

        self.assertEqual(config.max_chars, 4000)

    def test_pack_contexts_keeps_order_within_budget(self):
        contexts = [
            {"source": "a", "text": "12345"},
            {"source": "b", "text": "1234567890"},
            {"source": "c", "text": "12"},
        ]

        packed = pack_contexts(contexts, max_chars=9)

        self.assertEqual(packed, [{"source": "a", "text": "12345"}, {"source": "c", "text": "12"}])

    def test_pack_contexts_keeps_first_context_even_if_it_exceeds_budget(self):
        contexts = [{"source": "a", "text": "1234567890"}]

        self.assertEqual(pack_contexts(contexts, max_chars=3), contexts)


if __name__ == "__main__":
    unittest.main()
