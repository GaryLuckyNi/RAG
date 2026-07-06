from rag_app.query_understanding.schemas import (
    QueryUnderstandingRequest,
    QueryUnderstandingResult,
    QueryUnderstandingStrategy,
)
from rag_app.query_understanding.semantic_filter import semantic_filter


def understand_query(request: QueryUnderstandingRequest) -> QueryUnderstandingResult:
    query = request.query.strip()
    config = request.query_understanding
    if config.strategy == QueryUnderstandingStrategy.OFF:
        return QueryUnderstandingResult(
            original=query,
            standalone=query,
            selected_message_indexes=[],
            dropped_message_indexes=[],
            reason="query understanding disabled.",
        )
    if config.strategy != QueryUnderstandingStrategy.SEMANTIC_FILTER:
        raise ValueError(f"Unsupported query understanding strategy: {config.strategy}")
    return semantic_filter(query, request.conversation, config.max_history_messages)
