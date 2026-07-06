import unittest

from rag_app.query_rewriting import rewrite_queries


class QueryRewritingTest(unittest.TestCase):
    def test_rewrite_queries_includes_original_first(self):
        queries = rewrite_queries("RAG 是什么？")

        self.assertEqual(queries[0], "RAG 是什么？")

    def test_rewrite_queries_expands_rag_acronym(self):
        queries = rewrite_queries("RAG 是什么？")

        self.assertIn("Retrieval-Augmented Generation 是什么？", queries)
        self.assertIn("检索增强生成 是什么？", queries)

    def test_rewrite_queries_removes_duplicates(self):
        queries = rewrite_queries("检索增强生成 是什么？")

        self.assertEqual(len(queries), len(set(queries)))


if __name__ == "__main__":
    unittest.main()
