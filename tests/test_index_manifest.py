import tempfile
import unittest
from pathlib import Path

from rag_app.index_manifest import (
    DocumentManifestEntry,
    build_manifest,
    changed_documents,
    load_manifest,
    removed_documents,
    save_manifest,
)


class IndexManifestTest(unittest.TestCase):
    def test_build_manifest_records_hash_and_chunk_count(self):
        manifest = build_manifest(
            [
                {
                    "source_path": "knowledge/example.md",
                    "text": "hello",
                    "chunk_count": 2,
                    "index_version": "v1",
                }
            ]
        )

        entry = manifest["knowledge/example.md"]
        self.assertEqual(entry.source_path, "knowledge/example.md")
        self.assertEqual(entry.chunk_count, 2)
        self.assertEqual(entry.index_version, "v1")
        self.assertEqual(len(entry.content_hash), 64)

    def test_build_manifest_aggregates_multiple_parts_from_same_source(self):
        manifest = build_manifest(
            [
                {
                    "source_path": "knowledge/manual.pdf",
                    "text": "page one",
                    "chunk_count": 2,
                    "index_version": "v1",
                },
                {
                    "source_path": "knowledge/manual.pdf",
                    "text": "page two",
                    "chunk_count": 3,
                    "index_version": "v1",
                },
            ]
        )

        entry = manifest["knowledge/manual.pdf"]
        self.assertEqual(entry.chunk_count, 5)
        self.assertEqual(entry.index_version, "v1")

    def test_changed_documents_detects_new_and_changed_sources(self):
        old = {
            "a.md": DocumentManifestEntry(
                source_path="a.md",
                content_hash="old",
                chunk_count=1,
                index_version="v1",
            )
        }
        new = {
            "a.md": DocumentManifestEntry(
                source_path="a.md",
                content_hash="new",
                chunk_count=1,
                index_version="v1",
            ),
            "b.md": DocumentManifestEntry(
                source_path="b.md",
                content_hash="hash",
                chunk_count=1,
                index_version="v1",
            ),
        }

        self.assertEqual(changed_documents(old, new), ["a.md", "b.md"])

    def test_removed_documents_detects_deleted_sources(self):
        old = {
            "a.md": DocumentManifestEntry(
                source_path="a.md",
                content_hash="hash",
                chunk_count=1,
                index_version="v1",
            ),
            "b.md": DocumentManifestEntry(
                source_path="b.md",
                content_hash="hash",
                chunk_count=1,
                index_version="v1",
            ),
        }
        new = {
            "b.md": DocumentManifestEntry(
                source_path="b.md",
                content_hash="hash",
                chunk_count=1,
                index_version="v1",
            )
        }

        self.assertEqual(removed_documents(old, new), ["a.md"])

    def test_save_and_load_manifest_round_trip(self):
        manifest = {
            "a.md": DocumentManifestEntry(
                source_path="a.md",
                content_hash="hash",
                chunk_count=3,
                index_version="v1",
            )
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            save_manifest(manifest, path)
            loaded = load_manifest(path)

        self.assertEqual(loaded, manifest)


if __name__ == "__main__":
    unittest.main()
