import unittest

from rag_app.hybrid import bm25_search, exact_match_search, lexical_search, reciprocal_rank_fusion


class HybridSearchTest(unittest.TestCase):
    def test_lexical_search_ranks_keyword_matches_first(self):
        contexts = [
            {"source": "a.md · title · chunk 1", "text": "Python command line tools"},
            {"source": "b.md · title · chunk 1", "text": "RAG 检索增强生成"},
        ]

        results = lexical_search("什么是 RAG", contexts, limit=1)

        self.assertEqual(results, [{"source": "b.md · title · chunk 1", "text": "RAG 检索增强生成"}])

    def test_reciprocal_rank_fusion_merges_unique_sources(self):
        vector_results = [
            {"source": "a.md · title · chunk 1", "text": "A"},
            {"source": "b.md · title · chunk 1", "text": "B"},
        ]
        lexical_results = [
            {"source": "b.md · title · chunk 1", "text": "B"},
            {"source": "c.md · title · chunk 1", "text": "C"},
        ]

        fused = reciprocal_rank_fusion([vector_results, lexical_results], limit=3)

        self.assertEqual(
            [context["source"] for context in fused],
            [
                "b.md · title · chunk 1",
                "a.md · title · chunk 1",
                "c.md · title · chunk 1",
            ],
        )

    def test_exact_match_search_prioritizes_context_containing_question_text(self):
        contexts = [
            {"source": "a.md · title · chunk 1", "text": "普通 RAG 介绍"},
            {
                "source": "faq.md · title · chunk 2",
                "text": "问：如何重建索引？答：点击知识库里的重建按钮。",
            },
        ]

        results = exact_match_search("如何重建索引？", contexts, limit=1)

        self.assertEqual(results, [contexts[1]])

    def test_bm25_search_rewards_rare_specific_terms(self):
        contexts = [
            {"source": "generic.md · chunk 1", "text": "RAG RAG RAG 系统 文档"},
            {"source": "specific.md · chunk 1", "text": "RAG HYDE 查询扩展 文档"},
        ]

        results = bm25_search("RAG HYDE", contexts, limit=2)

        self.assertEqual(results[0]["source"], "specific.md · chunk 1")


if __name__ == "__main__":
    unittest.main()
