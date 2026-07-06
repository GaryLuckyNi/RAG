import unittest

from rag_app.chunking import (
    chunk_document_part_text,
    chunk_text,
    markdown_chunk_text,
    recursive_chunk_text,
)


class ChunkTextTest(unittest.TestCase):
    def test_short_text_returns_single_chunk(self):
        self.assertEqual(chunk_text("hello rag", chunk_size=20, overlap=5), ["hello rag"])

    def test_long_text_is_split_into_overlapping_chunks(self):
        chunks = chunk_text("abcdefghij", chunk_size=4, overlap=2)

        self.assertEqual(chunks, ["abcd", "cdef", "efgh", "ghij"])

    def test_overlap_must_be_smaller_than_chunk_size(self):
        with self.assertRaisesRegex(ValueError, "overlap must be smaller"):
            chunk_text("hello", chunk_size=4, overlap=4)

    def test_markdown_chunk_text_keeps_heading_with_following_paragraph(self):
        markdown = "# Intro\n\nRAG retrieves context.\n\n## Setup\n\nInstall dependencies."

        chunks = markdown_chunk_text(markdown, chunk_size=80, overlap=10)

        self.assertEqual(
            chunks,
            ["# Intro\n\nRAG retrieves context.", "## Setup\n\nInstall dependencies."],
        )

    def test_markdown_chunk_text_splits_large_sections(self):
        markdown = "# Intro\n\nabcdefghij"

        chunks = markdown_chunk_text(markdown, chunk_size=8, overlap=2)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(chunks[0].startswith("# Intro"))

    def test_recursive_chunk_text_prefers_paragraph_boundaries(self):
        text = "第一段介绍 RAG 架构。\n\n第二段介绍 rerank 策略。\n\n第三段介绍评估。"

        chunks = recursive_chunk_text(text, chunk_size=22, overlap_ratio=0.0)

        self.assertEqual(
            chunks,
            ["第一段介绍 RAG 架构。", "第二段介绍 rerank 策略。", "第三段介绍评估。"],
        )

    def test_recursive_chunk_text_falls_back_to_sentence_boundaries(self):
        text = "RAG 先检索上下文。然后 rerank 候选。最后生成答案。"

        chunks = recursive_chunk_text(text, chunk_size=18, overlap_ratio=0.0)

        self.assertEqual(chunks, ["RAG 先检索上下文。", "然后 rerank 候选。", "最后生成答案。"])

    def test_recursive_chunk_text_adds_overlap_from_previous_chunk(self):
        text = "第一段介绍 RAG 架构。\n\n第二段介绍 rerank 策略。"

        chunks = recursive_chunk_text(text, chunk_size=18, overlap_ratio=0.2)

        self.assertEqual(chunks[1], "架构。\n\n第二段介绍 rerank 策略。")

    def test_chunk_document_part_text_uses_table_strategy(self):
        text = "| 名称 | 说明 |\n| --- | --- |\n| RAG | 检索增强生成 |"

        chunks = chunk_document_part_text(text, source_type="markdown", part_type="table", chunk_size=10)

        self.assertEqual(chunks, [text])

    def test_chunk_document_part_text_uses_code_strategy(self):
        text = "def retrieve():\n    return 'context'"

        chunks = chunk_document_part_text(text, source_type="markdown", part_type="code", chunk_size=10)

        self.assertEqual(chunks, [text])


if __name__ == "__main__":
    unittest.main()
