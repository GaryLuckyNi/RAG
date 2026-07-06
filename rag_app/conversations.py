import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet


DEFAULT_CONVERSATION_DB_PATH = Path(".rag_conversations.sqlite3")
DEFAULT_CONVERSATION_KEY_PATH = Path(".rag_conversation.key")


class ConversationStore:
    def __init__(
        self,
        db_path: Path = DEFAULT_CONVERSATION_DB_PATH,
        encryption_key: str | None = None,
        key_path: Path = DEFAULT_CONVERSATION_KEY_PATH,
    ):
        self.db_path = db_path
        self.fernet = Fernet((encryption_key or _load_or_create_key(key_path)).encode())
        self._ensure_schema()

    def save_conversation(
        self,
        messages: list[dict[str, Any]],
        conversation_id: str,
        title: str | None = None,
    ) -> dict[str, Any]:
        updated_at = _latest_timestamp(messages)
        resolved_title = title or _title_from_messages(messages)
        with self._connect() as connection:
            connection.execute(
                """
                insert into conversations (id, title, created_at, updated_at)
                values (?, ?, ?, ?)
                on conflict(id) do update set
                  title = excluded.title,
                  updated_at = excluded.updated_at
                """,
                (conversation_id, resolved_title, updated_at, updated_at),
            )
            connection.execute("delete from messages where conversation_id = ?", (conversation_id,))
            for index, message in enumerate(messages):
                connection.execute(
                    """
                    insert into messages (
                      id,
                      conversation_id,
                      role,
                      content_ciphertext,
                      created_at,
                      status,
                      stage,
                      sources_json,
                      metadata_json,
                      position
                    )
                    values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        message["id"],
                        conversation_id,
                        message["role"],
                        self._encrypt(message.get("content", "")),
                        message.get("createdAt", updated_at),
                        message.get("status"),
                        message.get("stage"),
                        json.dumps(message.get("sources"), ensure_ascii=False),
                        json.dumps(message.get("metadata"), ensure_ascii=False),
                        index,
                    ),
                )
        return self.get_conversation(conversation_id) or {
            "id": conversation_id,
            "title": resolved_title,
            "updatedAt": updated_at,
            "messages": [],
        }

    def list_conversations(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                select conversations.id, conversations.title, conversations.updated_at, count(messages.id)
                from conversations
                left join messages on messages.conversation_id = conversations.id
                group by conversations.id
                order by conversations.updated_at desc
                """
            ).fetchall()
        return [
            {
                "id": row[0],
                "title": row[1],
                "updatedAt": row[2],
                "messageCount": int(row[3]),
            }
            for row in rows
        ]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            conversation = connection.execute(
                "select id, title, updated_at from conversations where id = ?",
                (conversation_id,),
            ).fetchone()
            if not conversation:
                return None
            messages = connection.execute(
                """
                select id, role, content_ciphertext, created_at, status, stage, sources_json, metadata_json
                from messages
                where conversation_id = ?
                order by position asc
                """,
                (conversation_id,),
            ).fetchall()
        return {
            "id": conversation[0],
            "title": conversation[1],
            "updatedAt": conversation[2],
            "messages": [self._message_from_row(row) for row in messages],
        }

    def delete_conversation(self, conversation_id: str) -> None:
        with self._connect() as connection:
            connection.execute("delete from messages where conversation_id = ?", (conversation_id,))
            connection.execute("delete from conversations where id = ?", (conversation_id,))

    def _ensure_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                create table if not exists conversations (
                  id text primary key,
                  title text not null,
                  created_at text not null,
                  updated_at text not null
                )
                """
            )
            connection.execute(
                """
                create table if not exists messages (
                  id text primary key,
                  conversation_id text not null,
                  role text not null,
                  content_ciphertext text not null,
                  created_at text not null,
                  status text,
                  stage text,
                  sources_json text,
                  metadata_json text,
                  position integer not null,
                  foreign key(conversation_id) references conversations(id)
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _encrypt(self, content: str) -> str:
        return self.fernet.encrypt(content.encode()).decode()

    def _decrypt(self, ciphertext: str) -> str:
        return self.fernet.decrypt(ciphertext.encode()).decode()

    def _message_from_row(self, row: sqlite3.Row | tuple) -> dict[str, Any]:
        message = {
            "id": row[0],
            "role": row[1],
            "content": self._decrypt(row[2]),
            "createdAt": row[3],
        }
        if row[4]:
            message["status"] = row[4]
        if row[5]:
            message["stage"] = row[5]
        sources = json.loads(row[6]) if row[6] else None
        metadata = json.loads(row[7]) if row[7] else None
        if sources is not None:
            message["sources"] = sources
        if metadata is not None:
            message["metadata"] = metadata
        return message


def _load_or_create_key(key_path: Path) -> str:
    env_key = os.environ.get("RAG_CONVERSATION_KEY")
    if env_key:
        return env_key
    if key_path.exists():
        return key_path.read_text().strip()

    key = Fernet.generate_key().decode()
    key_path.write_text(key)
    try:
        key_path.chmod(0o600)
    except OSError:
        pass
    return key


def _latest_timestamp(messages: list[dict[str, Any]]) -> str:
    timestamps = [message.get("createdAt") for message in messages if message.get("createdAt")]
    return max(timestamps) if timestamps else "1970-01-01T00:00:00.000Z"


def _title_from_messages(messages: list[dict[str, Any]]) -> str:
    first_user_message = next(
        (message for message in messages if message.get("role") == "user" and message.get("content")),
        None,
    )
    if not first_user_message:
        return "未命名会话"
    return str(first_user_message["content"])[:40]
