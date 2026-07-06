from dataclasses import dataclass
from typing import Any, Mapping, Protocol


@dataclass(frozen=True)
class GraphConfig:
    enabled: bool
    uri: str | None
    user: str | None
    password: str | None
    database: str


class NullGraphStore:
    def setup(self) -> None:
        pass

    def delete_source(self, source_path: str) -> None:
        pass

    def upsert_document(
        self,
        source_path: str,
        source_name: str,
        title: str,
        doc_type: str,
        visibility: str,
    ) -> None:
        pass

    def upsert_chunk(
        self,
        chunk_id: str,
        source_path: str,
        chunk_index: int,
        citation: str,
        text_preview: str,
    ) -> None:
        pass

    def upsert_entity(self, name: str, normalized_name: str, entity_type: str) -> None:
        pass

    def link_chunk_entity(self, chunk_id: str, normalized_name: str) -> None:
        pass

    def upsert_entity_relation(self, source: str, target: str, relation_type: str) -> None:
        pass

    def query_related_evidence(self, normalized_names: list[str], limit: int) -> list[dict[str, object]]:
        return []

    def close(self) -> None:
        pass


class GraphStore(Protocol):
    def setup(self) -> None:
        ...

    def delete_source(self, source_path: str) -> None:
        ...

    def upsert_document(
        self,
        source_path: str,
        source_name: str,
        title: str,
        doc_type: str,
        visibility: str,
    ) -> None:
        ...

    def upsert_chunk(
        self,
        chunk_id: str,
        source_path: str,
        chunk_index: int,
        citation: str,
        text_preview: str,
    ) -> None:
        ...

    def upsert_entity(self, name: str, normalized_name: str, entity_type: str) -> None:
        ...

    def link_chunk_entity(self, chunk_id: str, normalized_name: str) -> None:
        ...

    def upsert_entity_relation(self, source: str, target: str, relation_type: str) -> None:
        ...

    def query_related_evidence(self, normalized_names: list[str], limit: int) -> list[dict[str, object]]:
        ...

    def close(self) -> None:
        ...


class Neo4jGraphStore:
    def __init__(self, config: GraphConfig, driver: Any = None) -> None:
        self.config = config
        self.driver = driver or _neo4j_driver(config)

    def setup(self) -> None:
        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                CREATE CONSTRAINT document_source_path IF NOT EXISTS
                FOR (document:Document)
                REQUIRE document.source_path IS UNIQUE
                """
            )
            session.run(
                """
                CREATE CONSTRAINT chunk_chunk_id IF NOT EXISTS
                FOR (chunk:Chunk)
                REQUIRE chunk.chunk_id IS UNIQUE
                """
            )
            session.run(
                """
                CREATE CONSTRAINT entity_normalized_name IF NOT EXISTS
                FOR (entity:Entity)
                REQUIRE entity.normalized_name IS UNIQUE
                """
            )

    def delete_source(self, source_path: str) -> None:
        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                MATCH (document:Document {source_path: $source_path})
                OPTIONAL MATCH (document)-[:HAS_CHUNK]->(chunk:Chunk)
                DETACH DELETE document, chunk
                """,
                {"source_path": source_path},
            )
            session.run(
                """
                MATCH (source:Entity)-[relation:RELATED_TO]->(target:Entity)
                WHERE NOT EXISTS {
                    MATCH (source)<-[:MENTIONS]-(chunk:Chunk)-[:MENTIONS]->(target)
                }
                DELETE relation
                """
            )
            session.run(
                """
                MATCH (entity:Entity)
                WHERE NOT (entity)-[:MENTIONED_IN]->(:Chunk)
                DELETE entity
                """
            )

    def upsert_document(
        self,
        source_path: str,
        source_name: str,
        title: str,
        doc_type: str,
        visibility: str,
    ) -> None:
        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                MERGE (document:Document {source_path: $source_path})
                SET document.source_name = $source_name,
                    document.title = $title,
                    document.doc_type = $doc_type,
                    document.visibility = $visibility
                """,
                {
                    "source_path": source_path,
                    "source_name": source_name,
                    "title": title,
                    "doc_type": doc_type,
                    "visibility": visibility,
                },
            )

    def upsert_chunk(
        self,
        chunk_id: str,
        source_path: str,
        chunk_index: int,
        citation: str,
        text_preview: str,
    ) -> None:
        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                MATCH (document:Document {source_path: $source_path})
                MERGE (chunk:Chunk {chunk_id: $chunk_id})
                SET chunk.source_path = $source_path,
                    chunk.chunk_index = $chunk_index,
                    chunk.citation = $citation,
                    chunk.text_preview = $text_preview
                MERGE (document)-[:HAS_CHUNK]->(chunk)
                """,
                {
                    "chunk_id": chunk_id,
                    "source_path": source_path,
                    "chunk_index": chunk_index,
                    "citation": citation,
                    "text_preview": text_preview,
                },
            )

    def upsert_entity(self, name: str, normalized_name: str, entity_type: str) -> None:
        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                MERGE (entity:Entity {normalized_name: $normalized_name})
                SET entity.name = $name,
                    entity.entity_type = $entity_type
                """,
                {
                    "name": name,
                    "normalized_name": normalized_name,
                    "entity_type": entity_type,
                },
            )

    def link_chunk_entity(self, chunk_id: str, normalized_name: str) -> None:
        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                MATCH (chunk:Chunk {chunk_id: $chunk_id})
                MATCH (entity:Entity {normalized_name: $normalized_name})
                MERGE (chunk)-[:MENTIONS]->(entity)
                MERGE (entity)-[:MENTIONED_IN]->(chunk)
                """,
                {"chunk_id": chunk_id, "normalized_name": normalized_name},
            )

    def upsert_entity_relation(self, source: str, target: str, relation_type: str) -> None:
        if relation_type != "RELATED_TO":
            raise ValueError(f"Unsupported relation type: {relation_type}")

        with self.driver.session(database=self.config.database) as session:
            session.run(
                """
                MATCH (source:Entity {normalized_name: $source})
                MATCH (target:Entity {normalized_name: $target})
                MERGE (source)-[relation:RELATED_TO]->(target)
                """,
                {"source": source, "target": target},
            )

    def query_related_evidence(self, normalized_names: list[str], limit: int) -> list[dict[str, object]]:
        if not normalized_names or limit <= 0:
            return []

        with self.driver.session(database=self.config.database) as session:
            rows = session.run(
                """
                MATCH (seed:Entity)
                WHERE seed.normalized_name IN $normalized_names
                MATCH (seed)-[relation:RELATED_TO]->(related:Entity)
                MATCH (related)<-[:MENTIONS]-(chunk:Chunk)
                RETURN seed.name AS entity,
                       type(relation) AS relation,
                       related.name AS related_entity,
                       chunk.citation AS source,
                       chunk.text_preview AS text_preview
                ORDER BY source, related_entity
                LIMIT $limit
                """,
                {"normalized_names": normalized_names, "limit": limit},
            )
            return [dict(row) for row in rows]

    def close(self) -> None:
        self.driver.close()


def graph_config(environ: Mapping[str, str]) -> GraphConfig:
    uri = environ.get("NEO4J_URI")
    user = environ.get("NEO4J_USER")
    password = environ.get("NEO4J_PASSWORD")
    database = environ.get("NEO4J_DATABASE") or "neo4j"
    enabled = _enabled(environ.get("RAG_ENABLE_GRAPH")) and bool(uri and user and password)

    return GraphConfig(
        enabled=enabled,
        uri=uri,
        user=user,
        password=password,
        database=database,
    )


def graph_store_from_env(environ: Mapping[str, str]) -> GraphStore:
    config = graph_config(environ)
    if not config.enabled:
        return NullGraphStore()
    return Neo4jGraphStore(config)


def _enabled(value: str | None) -> bool:
    if value is None:
        return False
    return value.lower() in {"1", "true", "yes"}


def _neo4j_driver(config: GraphConfig) -> Any:
    from neo4j import GraphDatabase

    return GraphDatabase.driver(config.uri, auth=(config.user, config.password))
