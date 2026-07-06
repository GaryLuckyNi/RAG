from dataclasses import FrozenInstanceError
import unittest

from rag_app.graph_store import GraphConfig, NullGraphStore, graph_config, graph_store_from_env


class GraphStoreTest(unittest.TestCase):
    def test_graph_config_defaults_to_disabled(self):
        config = graph_config({})

        self.assertFalse(config.enabled)
        self.assertIsNone(config.uri)
        self.assertEqual(config.database, "neo4j")

    def test_graph_config_is_frozen(self):
        config = GraphConfig(
            enabled=False,
            uri=None,
            user=None,
            password=None,
            database="neo4j",
        )

        with self.assertRaises(FrozenInstanceError):
            config.enabled = True

    def test_graph_config_enables_only_with_required_credentials(self):
        config = graph_config(
            {
                "RAG_ENABLE_GRAPH": "true",
                "NEO4J_URI": "bolt://localhost:7687",
                "NEO4J_USER": "neo4j",
                "NEO4J_PASSWORD": "secret",
                "NEO4J_DATABASE": "rag",
            }
        )

        self.assertTrue(config.enabled)
        self.assertEqual(config.uri, "bolt://localhost:7687")
        self.assertEqual(config.user, "neo4j")
        self.assertEqual(config.password, "secret")
        self.assertEqual(config.database, "rag")

    def test_graph_config_accepts_trueish_enable_values_case_insensitively(self):
        for value in ("1", "true", "TRUE", "yes", "YeS"):
            with self.subTest(value=value):
                config = graph_config(
                    {
                        "RAG_ENABLE_GRAPH": value,
                        "NEO4J_URI": "bolt://localhost:7687",
                        "NEO4J_USER": "neo4j",
                        "NEO4J_PASSWORD": "secret",
                    }
                )

                self.assertTrue(config.enabled)

    def test_graph_config_disables_when_credentials_are_missing(self):
        config = graph_config({"RAG_ENABLE_GRAPH": "true", "NEO4J_URI": "bolt://localhost:7687"})

        self.assertFalse(config.enabled)

    def test_graph_store_from_env_returns_null_store_when_disabled(self):
        store = graph_store_from_env({})

        self.assertIsInstance(store, NullGraphStore)

    def test_null_store_accepts_indexing_calls(self):
        store = NullGraphStore()

        store.setup()
        store.delete_source("knowledge/example.md")
        store.upsert_document(
            source_path="knowledge/example.md",
            source_name="example.md",
            title="RAG 入门示例",
            doc_type="knowledge",
            visibility="public",
        )
        store.upsert_chunk(
            chunk_id="knowledge/example.md#1",
            source_path="knowledge/example.md",
            chunk_index=1,
            citation="example.md · RAG 入门示例 · chunk 1",
            text_preview="RAG 是检索增强生成。",
        )
        store.upsert_entity(name="RAG", normalized_name="rag", entity_type="acronym")
        store.link_chunk_entity("knowledge/example.md#1", "rag")
        store.upsert_entity_relation("rag", "llm", "RELATED_TO")
        store.close()

    def test_null_store_returns_no_related_evidence(self):
        store = NullGraphStore()

        self.assertEqual(store.query_related_evidence(["rag"], limit=5), [])


class FakeSession:
    def __init__(self):
        self.queries = []
        self.rows = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def run(self, query, parameters=None):
        self.queries.append((query, parameters or {}))
        return self.rows


class FakeDriver:
    def __init__(self):
        self.session_instance = FakeSession()
        self.databases = []
        self.closed = False

    def session(self, database=None):
        self.database = database
        self.databases.append(database)
        return self.session_instance

    def close(self):
        self.closed = True


class Neo4jGraphStoreTest(unittest.TestCase):
    def test_neo4j_store_writes_constraints_and_records(self):
        from rag_app.graph_store import Neo4jGraphStore

        fake_driver = FakeDriver()
        config = GraphConfig(
            enabled=True,
            uri="bolt://localhost:7687",
            user="neo4j",
            password="secret",
            database="rag",
        )
        store = Neo4jGraphStore(config, driver=fake_driver)

        store.setup()
        store.delete_source("knowledge/example.md")
        store.upsert_document(
            source_path="knowledge/example.md",
            source_name="example.md",
            title="RAG 入门示例",
            doc_type="knowledge",
            visibility="public",
        )
        store.upsert_chunk(
            chunk_id="knowledge/example.md#1",
            source_path="knowledge/example.md",
            chunk_index=1,
            citation="example.md · RAG 入门示例 · chunk 1",
            text_preview="RAG 是检索增强生成。",
        )
        store.upsert_entity("RAG", "rag", "acronym")
        store.link_chunk_entity("knowledge/example.md#1", "rag")
        store.upsert_entity_relation("rag", "llm", "RELATED_TO")
        store.close()

        queries = [query for query, _ in fake_driver.session_instance.queries]
        self.assertTrue(any("CREATE CONSTRAINT document_source_path" in query for query in queries))
        self.assertTrue(any("MERGE (document:Document" in query for query in queries))
        self.assertTrue(any("MERGE (chunk:Chunk" in query for query in queries))
        self.assertTrue(any("MERGE (entity:Entity" in query for query in queries))
        self.assertTrue(any("MERGE (chunk)-[:MENTIONS]->(entity)" in query for query in queries))
        self.assertTrue(any("MERGE (source)-[relation:RELATED_TO]->(target)" in query for query in queries))
        self.assertTrue(fake_driver.closed)
        self.assertTrue(fake_driver.databases)
        self.assertTrue(all(database == "rag" for database in fake_driver.databases))

        delete_parameters = fake_driver.session_instance.queries[3][1]
        self.assertEqual(delete_parameters, {"source_path": "knowledge/example.md"})

        cleanup_queries = [
            query
            for query, _ in fake_driver.session_instance.queries
            if "MATCH (source:Entity)-[relation:RELATED_TO]->(target:Entity)" in query
        ]
        self.assertTrue(cleanup_queries)
        self.assertTrue(
            any(
                "WHERE NOT EXISTS" in query
                and "MATCH (source)<-[:MENTIONS]-(chunk:Chunk)-[:MENTIONS]->(target)" in query
                and "DELETE relation" in query
                for query in cleanup_queries
            )
        )

        relation_parameters = next(
            parameters
            for query, parameters in fake_driver.session_instance.queries
            if "MERGE (source)-[relation:RELATED_TO]->(target)" in query
        )
        self.assertEqual(relation_parameters, {"source": "rag", "target": "llm"})

    def test_neo4j_store_rejects_unsupported_relation_type(self):
        from rag_app.graph_store import Neo4jGraphStore

        config = GraphConfig(
            enabled=True,
            uri="bolt://localhost:7687",
            user="neo4j",
            password="secret",
            database="rag",
        )
        store = Neo4jGraphStore(config, driver=FakeDriver())

        with self.assertRaises(ValueError) as error:
            store.upsert_entity_relation("rag", "llm", "DEPENDS_ON")

        self.assertEqual(str(error.exception), "Unsupported relation type: DEPENDS_ON")

    def test_neo4j_store_queries_related_evidence(self):
        from rag_app.graph_store import Neo4jGraphStore

        fake_driver = FakeDriver()
        fake_driver.session_instance.rows = [
            {
                "entity": "RAG",
                "relation": "RELATED_TO",
                "related_entity": "检索增强生成",
                "source": "example.md · RAG 入门示例 · chunk 1",
                "text_preview": "RAG 是检索增强生成。",
            }
        ]
        store = Neo4jGraphStore(
            GraphConfig(True, "bolt://localhost:7687", "neo4j", "secret", "rag"),
            driver=fake_driver,
        )

        rows = store.query_related_evidence(["rag"], limit=3)

        self.assertEqual(rows, fake_driver.session_instance.rows)
        query, parameters = fake_driver.session_instance.queries[-1]
        self.assertIn("MATCH (seed:Entity)", query)
        self.assertIn("MATCH (seed)-[relation:RELATED_TO]->(related:Entity)", query)
        self.assertEqual(parameters, {"normalized_names": ["rag"], "limit": 3})
        self.assertEqual(fake_driver.databases, ["rag"])

    def test_neo4j_store_skips_related_evidence_query_without_names(self):
        from rag_app.graph_store import Neo4jGraphStore

        fake_driver = FakeDriver()
        store = Neo4jGraphStore(
            GraphConfig(True, "bolt://localhost:7687", "neo4j", "secret", "rag"),
            driver=fake_driver,
        )

        rows = store.query_related_evidence([], limit=3)

        self.assertEqual(rows, [])
        self.assertEqual(fake_driver.session_instance.queries, [])
        self.assertEqual(fake_driver.databases, [])

    def test_neo4j_store_skips_related_evidence_query_without_positive_limit(self):
        from rag_app.graph_store import Neo4jGraphStore

        fake_driver = FakeDriver()
        store = Neo4jGraphStore(
            GraphConfig(True, "bolt://localhost:7687", "neo4j", "secret", "rag"),
            driver=fake_driver,
        )

        rows = store.query_related_evidence(["rag"], limit=0)

        self.assertEqual(rows, [])
        self.assertEqual(fake_driver.session_instance.queries, [])
        self.assertEqual(fake_driver.databases, [])


if __name__ == "__main__":
    unittest.main()
