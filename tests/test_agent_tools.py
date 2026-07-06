import unittest
from unittest.mock import patch

from rag_app.agent_tools import DefaultAgentTools, inspect_sources, merge_sources
from rag_app.graph_evidence import GraphEvidence


class FakeGraphStore:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class AgentToolsTest(unittest.TestCase):
    def test_merge_sources_preserves_order_and_deduplicates(self):
        sources = merge_sources(
            ["a.md · chunk 1", "b.md · chunk 1"],
            ["b.md · chunk 1", "c.md · chunk 1"],
        )

        self.assertEqual(sources, ["a.md · chunk 1", "b.md · chunk 1", "c.md · chunk 1"])

    def test_inspect_sources_merges_vector_and_graph_sources(self):
        vector_contexts = [{"source": "vector.md · chunk 1", "text": "vector"}]
        graph_evidence = [GraphEvidence("RAG", "RELATED_TO", "知识库", "graph.md · chunk 1", "graph")]

        sources = inspect_sources(vector_contexts, graph_evidence)

        self.assertEqual(sources, ["vector.md · chunk 1", "graph.md · chunk 1"])

    def test_retrieve_vector_context_delegates_to_injected_retriever(self):
        collection = object()
        environ = {"RAG_TOP_K": "3"}
        expected_contexts = [{"source": "vector.md · chunk 1", "text": "vector"}]
        calls = []

        def retrieve_contexts(question, received_collection, received_environ):
            calls.append((question, received_collection, received_environ))
            return expected_contexts

        tools = DefaultAgentTools(
            question_collection=collection,
            environ=environ,
            generation_config=object(),
            retrieve_contexts_fn=retrieve_contexts,
        )

        contexts = tools.retrieve_vector_context("RAG 是什么？")

        self.assertIs(contexts, expected_contexts)
        self.assertEqual(calls, [("RAG 是什么？", collection, environ)])

    def test_retrieve_graph_context_returns_evidence_and_closes_store(self):
        store = FakeGraphStore()
        environ = {"RAG_ENABLE_GRAPH": "true"}
        vector_contexts = [{"source": "vector.md · chunk 1", "text": "vector"}]
        expected_evidence = [GraphEvidence("RAG", "RELATED_TO", "知识库", "graph.md · chunk 1", "graph")]
        tools = DefaultAgentTools(
            question_collection=object(),
            environ=environ,
            generation_config=object(),
            retrieve_contexts_fn=lambda question, collection, received_environ: [],
        )

        with (
            patch("rag_app.agent_tools.graph_store_from_env", return_value=store) as graph_store_from_env,
            patch("rag_app.agent_tools.retrieve_graph_evidence", return_value=expected_evidence) as retrieve_graph_evidence,
        ):
            evidence = tools.retrieve_graph_context("RAG 是什么？", vector_contexts)

        self.assertIs(evidence, expected_evidence)
        self.assertTrue(store.closed)
        graph_store_from_env.assert_called_once_with(environ)
        retrieve_graph_evidence.assert_called_once_with("RAG 是什么？", vector_contexts, store, environ)

    def test_retrieve_graph_context_returns_empty_and_closes_store_when_retrieval_fails(self):
        store = FakeGraphStore()
        tools = DefaultAgentTools(
            question_collection=object(),
            environ={},
            generation_config=object(),
            retrieve_contexts_fn=lambda question, collection, environ: [],
        )

        with (
            patch("rag_app.agent_tools.graph_store_from_env", return_value=store),
            patch("rag_app.agent_tools.retrieve_graph_evidence", side_effect=RuntimeError("graph unavailable")),
        ):
            evidence = tools.retrieve_graph_context("RAG 是什么？", [])

        self.assertEqual(evidence, [])
        self.assertTrue(store.closed)

    def test_retrieve_graph_context_returns_empty_when_store_creation_fails(self):
        tools = DefaultAgentTools(
            question_collection=object(),
            environ={},
            generation_config=object(),
            retrieve_contexts_fn=lambda question, collection, environ: [],
        )

        with patch("rag_app.agent_tools.graph_store_from_env", side_effect=RuntimeError("graph unavailable")):
            evidence = tools.retrieve_graph_context("RAG 是什么？", [])

        self.assertEqual(evidence, [])

    def test_answer_with_evidence_uses_normal_prompt_without_graph_evidence(self):
        calls = []
        generation_config = object()

        def generate_answer(prompt, config):
            calls.append((prompt, config))
            return "answer"

        tools = DefaultAgentTools(
            question_collection=object(),
            environ={},
            generation_config=generation_config,
            retrieve_contexts_fn=lambda question, collection, environ: [],
            generate_answer_fn=generate_answer,
        )

        answer = tools.answer_with_evidence(
            "RAG 是什么？",
            [{"source": "vector.md · chunk 1", "text": "vector"}],
            [],
        )

        self.assertEqual(answer, "answer")
        self.assertEqual(len(calls), 1)
        self.assertIn("Context:", calls[0][0])
        self.assertNotIn("Graph Evidence:", calls[0][0])
        self.assertIs(calls[0][1], generation_config)

    def test_answer_with_evidence_uses_graph_prompt_with_graph_evidence(self):
        calls = []
        generation_config = object()
        graph_evidence = [GraphEvidence("RAG", "RELATED_TO", "知识库", "graph.md · chunk 1", "graph")]

        def generate_answer(prompt, config):
            calls.append((prompt, config))
            return "answer"

        tools = DefaultAgentTools(
            question_collection=object(),
            environ={},
            generation_config=generation_config,
            retrieve_contexts_fn=lambda question, collection, environ: [],
            generate_answer_fn=generate_answer,
        )

        answer = tools.answer_with_evidence(
            "RAG 是什么？",
            [{"source": "vector.md · chunk 1", "text": "vector"}],
            graph_evidence,
        )

        self.assertEqual(answer, "answer")
        self.assertEqual(len(calls), 1)
        self.assertIn("Graph Evidence:", calls[0][0])
        self.assertIs(calls[0][1], generation_config)


if __name__ == "__main__":
    unittest.main()
