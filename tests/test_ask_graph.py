import io
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

import ask


class FakeGraphStore:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class AskGraphTest(unittest.TestCase):
    def test_graph_store_factory_failure_returns_empty_evidence_and_warns(self):
        stderr = io.StringIO()

        with patch.object(ask, "graph_store_from_env", side_effect=RuntimeError("driver missing")):
            with redirect_stderr(stderr):
                evidence = ask.retrieve_optional_graph_evidence("question", [], {})

        self.assertEqual(evidence, [])
        self.assertIn("graph store could not be opened", stderr.getvalue())
        self.assertIn("driver missing", stderr.getvalue())

    def test_graph_retrieval_failure_closes_store_returns_empty_evidence_and_warns(self):
        store = FakeGraphStore()
        stderr = io.StringIO()

        with patch.object(ask, "graph_store_from_env", return_value=store):
            with patch.object(ask, "retrieve_graph_evidence", side_effect=RuntimeError("query failed")):
                with redirect_stderr(stderr):
                    evidence = ask.retrieve_optional_graph_evidence("question", [], {})

        self.assertEqual(evidence, [])
        self.assertTrue(store.closed)
        self.assertIn("graph retrieval failed", stderr.getvalue())
        self.assertIn("query failed", stderr.getvalue())

    def test_successful_graph_retrieval_returns_evidence_and_closes_store(self):
        store = FakeGraphStore()
        expected_evidence = [object()]

        with patch.object(ask, "graph_store_from_env", return_value=store):
            with patch.object(ask, "retrieve_graph_evidence", return_value=expected_evidence):
                evidence = ask.retrieve_optional_graph_evidence("question", [], {})

        self.assertEqual(evidence, expected_evidence)
        self.assertTrue(store.closed)


if __name__ == "__main__":
    unittest.main()
