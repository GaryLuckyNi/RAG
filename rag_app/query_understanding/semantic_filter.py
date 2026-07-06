import re

from rag_app.query_understanding.schemas import ConversationPayload, QueryUnderstandingResult, WarningMessage


REFERENCE_WORDS = {"它", "这个", "那个", "该方案", "刚才那个"}
TOPIC_PATTERNS = [
    (re.compile(r"生产级\s*RAG.*rerank|rerank.*生产级\s*RAG|RAG.*rerank|rerank.*RAG", re.IGNORECASE), "生产级 RAG 中 rerank"),
    (re.compile(r"query\s*rewrite|查询改写", re.IGNORECASE), "query rewrite"),
    (re.compile(r"hybrid\s*search|混合检索", re.IGNORECASE), "hybrid search"),
]


def semantic_filter(query: str, conversation: ConversationPayload, max_history_messages: int) -> QueryUnderstandingResult:
    original = query.strip()
    messages = conversation.messages[-max(max_history_messages, 0) :]
    offset = len(conversation.messages) - len(messages)
    topic = _latest_topic(messages)
    selected = _selected_indexes(messages, offset, topic)
    dropped = [index for index in range(len(conversation.messages)) if index not in selected]

    if not _needs_reference_resolution(original):
        return QueryUnderstandingResult(
            original=original,
            standalone=original,
            selected_message_indexes=selected,
            dropped_message_indexes=dropped,
            reason="当前 query 已经可以独立检索。",
        )

    if not topic:
        return QueryUnderstandingResult(
            original=original,
            standalone=original,
            selected_message_indexes=[],
            dropped_message_indexes=list(range(len(conversation.messages))),
            reason="没有找到足够明确的历史主题，保留原始 query。",
            warnings=[
                WarningMessage(
                    code="query_understanding_unclear",
                    message="无法从对话历史中可靠解析指代关系，已使用原始 query 检索。",
                )
            ],
        )

    standalone = _resolve_reference(original, topic)
    return QueryUnderstandingResult(
        original=original,
        standalone=standalone,
        selected_message_indexes=selected,
        dropped_message_indexes=dropped,
        reason=f"当前问题中的指代词指向历史主题：{topic}。",
    )


def _needs_reference_resolution(query: str) -> bool:
    return any(word in query for word in REFERENCE_WORDS)


def _latest_topic(messages) -> str:
    for message in reversed(messages):
        content = message.content.strip()
        for pattern, topic in TOPIC_PATTERNS:
            if pattern.search(content):
                return topic
    return ""


def _selected_indexes(messages, offset: int, topic: str) -> list[int]:
    if not topic:
        return []
    selected = []
    topic_terms = [term for term in re.split(r"\s+|中", topic) if term]
    for local_index, message in enumerate(messages):
        if any(term.lower() in message.content.lower() for term in topic_terms):
            selected.append(offset + local_index)
    return selected


def _resolve_reference(query: str, topic: str) -> str:
    standalone = query.strip()
    for word in sorted(REFERENCE_WORDS, key=len, reverse=True):
        standalone = standalone.replace(word, f"{topic} ")
    standalone = re.sub(r"\s+", " ", standalone)
    standalone = standalone.replace(" ？", "？").replace(" ?", "?")
    return standalone
