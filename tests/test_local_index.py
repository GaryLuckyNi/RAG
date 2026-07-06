import tempfile
import unittest
from pathlib import Path

from rag_app.local_index import (
    LocalIndex,
    RetrievedChunk,
    build_local_index,
    load_local_index,
    save_local_index,
)


class LocalIndexTest(unittest.TestCase):
    def test_search_returns_most_relevant_chunk_first(self):
        index = build_local_index(
            [
                {"source": "rag.md", "text": "RAG 会先检索相关资料再回答问题"},
                {"source": "python.md", "text": "Python 可以用于编写命令行工具"},
            ]
        )

        results = index.search("什么是检索增强生成", limit=1)

        self.assertEqual(results, [RetrievedChunk(source="rag.md", text="RAG 会先检索相关资料再回答问题")])

    def test_save_and_load_round_trip(self):
        index = LocalIndex(chunks=[{"source": "a.md", "text": "hello rag"}])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            save_local_index(index, path)
            loaded = load_local_index(path)

        self.assertEqual(loaded.chunks, [{"source": "a.md", "text": "hello rag"}])


if __name__ == "__main__":
    unittest.main()
