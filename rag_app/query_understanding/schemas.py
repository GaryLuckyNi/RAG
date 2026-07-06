from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class QueryUnderstandingStrategy(str, Enum):
    OFF = "off"
    SEMANTIC_FILTER = "semantic_filter"


@dataclass(frozen=True)
class WarningMessage:
    code: str
    message: str


@dataclass(frozen=True)
class ConversationMessage:
    role: Literal["user", "assistant", "system"]
    content: str


@dataclass(frozen=True)
class ConversationPayload:
    messages: list[ConversationMessage] = field(default_factory=list)


@dataclass(frozen=True)
class QueryUnderstandingConfig:
    strategy: QueryUnderstandingStrategy = QueryUnderstandingStrategy.OFF
    max_history_messages: int = 8


@dataclass(frozen=True)
class QueryUnderstandingRequest:
    query: str
    conversation: ConversationPayload = field(default_factory=ConversationPayload)
    query_understanding: QueryUnderstandingConfig = field(default_factory=QueryUnderstandingConfig)


@dataclass(frozen=True)
class QueryUnderstandingResult:
    original: str
    standalone: str
    selected_message_indexes: list[int]
    dropped_message_indexes: list[int]
    reason: str
    warnings: list[WarningMessage] = field(default_factory=list)
