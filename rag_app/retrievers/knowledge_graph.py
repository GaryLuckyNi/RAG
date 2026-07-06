from rag_app.query_understanding.schemas import WarningMessage
from rag_app.retrievers.schemas import RetrievalQuery, RetrievalResult


class KnowledgeGraphRetriever:
    name = "knowledge_graph"

    def retrieve(
        self,
        query: RetrievalQuery,
        collection: object,
        contexts: list[dict[str, object]],
    ) -> RetrievalResult:
        return RetrievalResult(
            warnings=[
                WarningMessage(
                    code="graph_retrieval_not_implemented",
                    message="Knowledge graph retrieval is reserved as a future retrieval type and was not executed.",
                )
            ]
        )
