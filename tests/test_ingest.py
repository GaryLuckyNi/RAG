import unittest
from pathlib import Path

from ingest import chunks_for_document, chunks_for_part, graph_sources_to_index, missing_indexed_sources
from rag_app.document_parts import DocumentPart


class IngestTest(unittest.TestCase):
    def test_chunks_for_markdown_uses_heading_sections(self):
        chunks = chunks_for_document(
            Path("knowledge/example.md"),
            "# A\n\none\n\n## B\n\ntwo",
        )

        self.assertEqual(chunks, ["# A\n\none", "## B\n\ntwo"])

    def test_chunks_for_part_uses_markdown_sections_only_for_text_markdown(self):
        markdown_part = DocumentPart(
            source=Path("knowledge/example.md"),
            kind="text",
            text="# A\n\none\n\n## B\n\ntwo",
            metadata={"source_type": "markdown"},
        )
        pdf_part = DocumentPart(
            source=Path("knowledge/manual.pdf"),
            kind="pdf_page",
            text="# A\n\none\n\n## B\n\ntwo",
            metadata={"source_type": "pdf", "page_number": "1"},
        )

        self.assertEqual(chunks_for_part(markdown_part), ["# A\n\none", "## B\n\ntwo"])
        self.assertEqual(
            chunks_for_part(pdf_part),
            ["PDF file: knowledge/manual.pdf\nPage: 1\n\n# A\n\none\n\n## B\n\ntwo"],
        )

    def test_missing_indexed_sources_returns_manifest_entries_not_in_chroma(self):
        manifest = {
            "knowledge/dify.md": {"hash": "a"},
            "knowledge/example.md": {"hash": "b"},
        }

        missing = missing_indexed_sources(
            manifest,
            indexed_sources={"knowledge/example.md"},
        )

        self.assertEqual(missing, ["knowledge/dify.md"])

    def test_graph_sources_to_index_backfills_all_sources_when_graph_enabled(self):
        graph_changed, graph_removed, should_return_early = graph_sources_to_index(
            changed=[],
            removed=[],
            all_sources=["knowledge/a.md", "knowledge/b.md"],
            graph_enabled=True,
        )

        self.assertEqual(graph_changed, ["knowledge/a.md", "knowledge/b.md"])
        self.assertEqual(graph_removed, [])
        self.assertFalse(should_return_early)

    def test_graph_sources_to_index_returns_early_when_no_changes_and_graph_disabled(self):
        graph_changed, graph_removed, should_return_early = graph_sources_to_index(
            changed=[],
            removed=[],
            all_sources=["knowledge/a.md"],
            graph_enabled=False,
        )

        self.assertEqual(graph_changed, [])
        self.assertEqual(graph_removed, [])
        self.assertTrue(should_return_early)


class FakeGraphStore:
    def __init__(self):
        self.calls = []

    def setup(self):
        self.calls.append(("setup",))

    def delete_source(self, source_path):
        self.calls.append(("delete_source", source_path))

    def upsert_document(self, source_path, source_name, title, doc_type, visibility):
        self.calls.append(("upsert_document", source_path, source_name, title, doc_type, visibility))

    def upsert_chunk(self, chunk_id, source_path, chunk_index, citation, text_preview):
        self.calls.append(("upsert_chunk", chunk_id, source_path, chunk_index, citation, text_preview))

    def upsert_entity(self, name, normalized_name, entity_type):
        self.calls.append(("upsert_entity", name, normalized_name, entity_type))

    def link_chunk_entity(self, chunk_id, normalized_name):
        self.calls.append(("link_chunk_entity", chunk_id, normalized_name))

    def upsert_entity_relation(self, source, target, relation_type):
        self.calls.append(("upsert_entity_relation", source, target, relation_type))

    def close(self):
        self.calls.append(("close",))


class FailingGraphStore(FakeGraphStore):
    def upsert_document(self, source_path, source_name, title, doc_type, visibility):
        super().upsert_document(source_path, source_name, title, doc_type, visibility)
        raise RuntimeError("graph write failed")


class GraphIngestTest(unittest.TestCase):
    def test_index_graph_records_writes_documents_chunks_entities_and_relations(self):
        from ingest import index_graph_records
        from rag_app.entity_extraction import graph_record_for_chunk
        from rag_app.metadata import build_chunk_metadata

        graph_store = FakeGraphStore()
        source_path = Path("knowledge/example.md")
        metadata = build_chunk_metadata(source_path, "# RAG 入门示例\nRAG 是检索增强生成。", 1)
        graph_record = graph_record_for_chunk(
            chunk_id="knowledge/example.md#1",
            source_path="knowledge/example.md",
            citation=metadata["citation"],
            text="# RAG 入门示例\nRAG 是检索增强生成。",
        )

        index_graph_records(
            graph_store=graph_store,
            changed_source_paths=["knowledge/example.md"],
            removed_source_paths=["knowledge/old.md"],
            graph_records_by_source={"knowledge/example.md": [graph_record]},
            metadata_by_source={"knowledge/example.md": metadata},
        )

        call_names = [call[0] for call in graph_store.calls]
        self.assertEqual(graph_store.calls[0], ("setup",))
        self.assertIn(("delete_source", "knowledge/old.md"), graph_store.calls)
        self.assertIn(("delete_source", "knowledge/example.md"), graph_store.calls)
        self.assertTrue(any(call[0] == "upsert_document" for call in graph_store.calls))
        self.assertTrue(any(call[0] == "upsert_chunk" for call in graph_store.calls))
        self.assertTrue(any(call[0] == "upsert_entity" for call in graph_store.calls))
        self.assertTrue(any(call[0] == "link_chunk_entity" for call in graph_store.calls))
        self.assertTrue(any(call[0] == "upsert_entity_relation" for call in graph_store.calls))
        self.assertLess(
            graph_store.calls.index(("delete_source", "knowledge/old.md")),
            call_names.index("upsert_document"),
        )
        self.assertEqual(graph_store.calls[-1], ("close",))

    def test_index_graph_records_upserts_empty_changed_source_from_document_metadata(self):
        from ingest import index_graph_records
        from rag_app.metadata import build_chunk_metadata

        graph_store = FakeGraphStore()
        source_path = Path("knowledge/empty.md")
        metadata = build_chunk_metadata(source_path, "   ", 1)

        index_graph_records(
            graph_store=graph_store,
            changed_source_paths=["knowledge/empty.md"],
            removed_source_paths=[],
            graph_records_by_source={"knowledge/empty.md": []},
            metadata_by_source={"knowledge/empty.md": metadata},
        )

        self.assertIn(
            ("upsert_document", "knowledge/empty.md", "empty.md", "empty", "knowledge", "public"),
            graph_store.calls,
        )
        self.assertFalse(any(call[0] == "upsert_chunk" for call in graph_store.calls))
        self.assertEqual(graph_store.calls[-1], ("close",))

    def test_index_graph_records_closes_and_reraises_when_upsert_fails(self):
        from ingest import index_graph_records
        from rag_app.metadata import build_chunk_metadata

        graph_store = FailingGraphStore()
        source_path = Path("knowledge/example.md")
        metadata = build_chunk_metadata(source_path, "# Example", 1)

        with self.assertRaisesRegex(RuntimeError, "graph write failed"):
            index_graph_records(
                graph_store=graph_store,
                changed_source_paths=["knowledge/example.md"],
                removed_source_paths=[],
                graph_records_by_source={"knowledge/example.md": []},
                metadata_by_source={"knowledge/example.md": metadata},
            )

        self.assertEqual(graph_store.calls[-1], ("close",))


if __name__ == "__main__":
    unittest.main()
