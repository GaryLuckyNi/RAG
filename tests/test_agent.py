import unittest

from rag_app.agent import AgentConfig, AgentStep, run_react_agent


class FakeTools:
    def __init__(self):
        self.calls = []

    def retrieve_vector_context(self, question):
        self.calls.append(("retrieve_vector_context", question))
        return [{"source": "example.md · chunk 1", "text": "RAG 是检索增强生成。"}]

    def retrieve_graph_context(self, question, vector_contexts):
        self.calls.append(("retrieve_graph_context", question, len(vector_contexts)))
        return []

    def inspect_sources(self, vector_contexts, graph_evidence):
        self.calls.append(("inspect_sources", len(vector_contexts), len(graph_evidence)))
        return ["example.md · chunk 1"]

    def answer_with_evidence(self, question, vector_contexts, graph_evidence):
        self.calls.append(("answer_with_evidence", question, len(vector_contexts), len(graph_evidence)))
        return "RAG 是检索增强生成。"


class NoContextTools(FakeTools):
    def retrieve_vector_context(self, question):
        self.calls.append(("retrieve_vector_context", question))
        return []


class AgentTest(unittest.TestCase):
    def test_agent_config_defaults(self):
        config = AgentConfig.from_env({})

        self.assertEqual(config.max_steps, 4)
        self.assertTrue(config.enable_trace)

    def test_run_react_agent_calls_tools_in_order_and_records_steps(self):
        tools = FakeTools()

        result = run_react_agent("RAG 是什么？", tools, AgentConfig(max_steps=4, enable_trace=True))

        self.assertEqual(result.answer, "RAG 是检索增强生成。")
        self.assertEqual(result.sources, ["example.md · chunk 1"])
        self.assertEqual(
            [step.action for step in result.steps],
            [
                "retrieve_vector_context",
                "retrieve_graph_context",
                "inspect_sources",
                "answer_with_evidence",
            ],
        )
        self.assertEqual(tools.calls[0], ("retrieve_vector_context", "RAG 是什么？"))

    def test_run_react_agent_respects_max_steps(self):
        tools = FakeTools()

        result = run_react_agent("RAG 是什么？", tools, AgentConfig(max_steps=2, enable_trace=True))

        self.assertEqual(result.answer, "")
        self.assertEqual([step.action for step in result.steps], ["retrieve_vector_context", "retrieve_graph_context"])
        self.assertEqual(result.sources, [])

    def test_run_react_agent_stops_when_vector_context_is_empty(self):
        tools = NoContextTools()

        result = run_react_agent("unknown question", tools, AgentConfig(max_steps=4, enable_trace=True))

        self.assertEqual(result.answer, "")
        self.assertEqual(result.sources, [])
        self.assertEqual(result.vector_contexts, [])
        self.assertEqual(result.graph_evidence, [])
        self.assertEqual([step.action for step in result.steps], ["retrieve_vector_context"])
        self.assertEqual(tools.calls, [("retrieve_vector_context", "unknown question")])

    def test_agent_step_to_trace_metadata(self):
        step = AgentStep(
            step_index=1,
            thought="Need vector context.",
            action="retrieve_vector_context",
            action_input="RAG 是什么？",
            observation="1 vector contexts",
        )

        self.assertEqual(
            step.to_trace_metadata(),
            {
                "step_index": 1,
                "thought": "Need vector context.",
                "action": "retrieve_vector_context",
                "action_input": "RAG 是什么？",
                "observation": "1 vector contexts",
            },
        )


if __name__ == "__main__":
    unittest.main()
