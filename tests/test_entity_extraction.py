import unittest

from rag_app.entity_extraction import (
    Entity,
    GraphChunkRecord,
    build_relations,
    extract_entities,
    graph_record_for_chunk,
    normalize_entity_name,
)


class EntityExtractionTest(unittest.TestCase):
    def test_normalize_entity_name_strips_and_lowercases_ascii(self):
        self.assertEqual(normalize_entity_name("  RAG  "), "rag")
        self.assertEqual(normalize_entity_name("RAG\t API\nLLM"), "rag api llm")
        self.assertEqual(normalize_entity_name(" 检索增强生成 "), "检索增强生成")
        self.assertEqual(normalize_entity_name("检索增强\t生成"), "检索增强 生成")

    def test_extract_entities_finds_markdown_headings_acronyms_and_chinese_terms(self):
        text = "# RAG 入门示例\nRAG 也叫检索增强生成。LLM 可以结合知识库回答问题。"

        entities = extract_entities(text)

        self.assertEqual(
            [(entity.name, entity.normalized_name, entity.entity_type) for entity in entities],
            [
                ("RAG 入门示例", "RAG 入门示例", "heading"),
                ("RAG", "rag", "acronym"),
                ("检索增强生成", "检索增强生成", "term"),
                ("LLM", "llm", "acronym"),
                ("知识库", "知识库", "term"),
            ],
        )

    def test_extract_entities_removes_duplicates_by_normalized_name(self):
        entities = extract_entities("# Api\nAPI 可以调用知识库。")

        self.assertEqual(
            [(entity.name, entity.normalized_name, entity.entity_type) for entity in entities],
            [
                ("Api", "api", "heading"),
                ("知识库", "知识库", "term"),
            ],
        )

    def test_build_relations_creates_sorted_unique_related_to_edges(self):
        entities = [
            Entity(name="RAG", normalized_name="rag", entity_type="acronym"),
            Entity(name="rag", normalized_name="rag", entity_type="acronym"),
            Entity(name="LLM", normalized_name="llm", entity_type="acronym"),
            Entity(name="检索增强生成", normalized_name="检索增强生成", entity_type="term"),
        ]

        relations = build_relations(entities)

        self.assertEqual(
            [(relation.source, relation.target, relation.relation_type) for relation in relations],
            [
                ("llm", "rag", "RELATED_TO"),
                ("llm", "检索增强生成", "RELATED_TO"),
                ("rag", "检索增强生成", "RELATED_TO"),
            ],
        )

    def test_graph_record_for_chunk_contains_entities_relations_and_chunk_metadata(self):
        long_text = "# RAG 入门示例\n" + "RAG 是检索增强生成。" * 30
        record = graph_record_for_chunk(
            chunk_id="knowledge/example.md#1",
            source_path="knowledge/example.md",
            citation="example.md · RAG 入门示例 · chunk 1",
            text=long_text,
        )

        self.assertIsInstance(record, GraphChunkRecord)
        self.assertEqual(record.chunk_id, "knowledge/example.md#1")
        self.assertEqual(record.source_path, "knowledge/example.md")
        self.assertEqual(record.citation, "example.md · RAG 入门示例 · chunk 1")
        self.assertEqual(record.text_preview, " ".join(long_text.split())[:240])
        self.assertEqual(len(record.text_preview), 240)
        self.assertTrue(record.entities)
        self.assertTrue(record.relations)


if __name__ == "__main__":
    unittest.main()
