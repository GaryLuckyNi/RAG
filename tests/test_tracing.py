import json
import tempfile
import unittest
from pathlib import Path

from rag_app.tracing import TraceEvent, write_trace


class TracingTest(unittest.TestCase):
    def test_write_trace_appends_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            write_trace(
                TraceEvent(
                    kind="ask",
                    question="RAG 是什么？",
                    sources=["example.md · RAG 入门示例 · chunk 1"],
                    metadata={"duration_ms": 12},
                ),
                path=path,
            )

            data = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(data["kind"], "ask")
        self.assertEqual(data["question"], "RAG 是什么？")
        self.assertEqual(data["sources"], ["example.md · RAG 入门示例 · chunk 1"])
        self.assertEqual(data["metadata"], {"duration_ms": 12})
        self.assertIn("timestamp", data)


if __name__ == "__main__":
    unittest.main()
