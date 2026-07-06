import unittest
from types import SimpleNamespace
from unittest import mock

from rag_app.agent import AgentStep


class AgentAskTest(unittest.TestCase):
    def test_format_agent_steps_lists_react_trace(self):
        from agent_ask import format_agent_steps

        steps = [
            AgentStep(1, "Need vector context.", "retrieve_vector_context", "RAG?", "1 vector contexts"),
            AgentStep(2, "Answer.", "answer_with_evidence", "RAG?", "10 answer chars"),
        ]

        formatted = format_agent_steps(steps)

        self.assertIn("Step 1", formatted)
        self.assertIn("Thought: Need vector context.", formatted)
        self.assertIn("Action: retrieve_vector_context", formatted)
        self.assertIn("Observation: 10 answer chars", formatted)

    def test_format_agent_steps_import_does_not_require_chromadb(self):
        import builtins
        import sys

        sys.modules.pop("agent_ask", None)
        sys.modules.pop("chromadb", None)
        real_import = builtins.__import__

        def reject_chromadb(name, *args, **kwargs):
            if name == "chromadb":
                raise ModuleNotFoundError("No module named 'chromadb'")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=reject_chromadb):
            from agent_ask import format_agent_steps

        formatted = format_agent_steps([])

        self.assertEqual(formatted, "No agent steps were recorded.")

    def test_ensure_agent_result_is_answerable_rejects_sources_without_answer(self):
        from agent_ask import ensure_agent_result_is_answerable

        result = SimpleNamespace(answer="", sources=["example.md · chunk 1"])

        with self.assertRaises(SystemExit):
            ensure_agent_result_is_answerable(result)

    def test_ensure_agent_result_is_answerable_rejects_answer_without_sources(self):
        from agent_ask import ensure_agent_result_is_answerable

        result = SimpleNamespace(answer="RAG is retrieval augmented generation.", sources=[])

        with self.assertRaises(SystemExit):
            ensure_agent_result_is_answerable(result)

    def test_ensure_agent_result_is_answerable_allows_answer_with_sources(self):
        from agent_ask import ensure_agent_result_is_answerable

        result = SimpleNamespace(answer="RAG is retrieval augmented generation.", sources=["example.md · chunk 1"])

        ensure_agent_result_is_answerable(result)


if __name__ == "__main__":
    unittest.main()
