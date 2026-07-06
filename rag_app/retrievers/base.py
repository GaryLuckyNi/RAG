from typing import Protocol

from rag_app.retrievers.schemas import RetrievalQuery, RetrievalResult


class Retriever(Protocol):
    name: str

    def retrieve(
        self,
        query: RetrievalQuery,
        collection: object,
        contexts: list[dict[str, object]],
    ) -> RetrievalResult:
        ...
