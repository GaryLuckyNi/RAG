import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cryptography.fernet import Fernet

from rag_app.conversations import ConversationStore


class ConversationStoreTest(unittest.TestCase):
    def test_save_encrypts_message_content_and_reads_plaintext(self):
        with TemporaryDirectory() as directory:
            db_path = Path(directory) / "conversations.sqlite3"
            store = ConversationStore(db_path=db_path, encryption_key=Fernet.generate_key().decode())

            saved = store.save_conversation(
                [
                    {
                        "id": "user-1",
                        "role": "user",
                        "content": "我的手机号是 13800138000",
                        "createdAt": "2026-05-29T10:00:00.000Z",
                        "status": "complete",
                    }
                ],
                conversation_id="conversation-1",
                title="隐私测试",
            )

            loaded = store.get_conversation(saved["id"])
            self.assertEqual(loaded["messages"][0]["content"], "我的手机号是 13800138000")

            with sqlite3.connect(db_path) as connection:
                stored_content = connection.execute("select content_ciphertext from messages").fetchone()[0]

            self.assertNotIn("13800138000", stored_content)
            self.assertNotIn("我的手机号", stored_content)

    def test_delete_conversation_removes_messages(self):
        with TemporaryDirectory() as directory:
            store = ConversationStore(
                db_path=Path(directory) / "conversations.sqlite3",
                encryption_key=Fernet.generate_key().decode(),
            )
            store.save_conversation(
                [
                    {
                        "id": "assistant-1",
                        "role": "assistant",
                        "content": "回答内容",
                        "createdAt": "2026-05-29T10:00:00.000Z",
                        "status": "complete",
                    }
                ],
                conversation_id="conversation-1",
                title="删除测试",
            )

            store.delete_conversation("conversation-1")

            self.assertIsNone(store.get_conversation("conversation-1"))
            self.assertEqual(store.list_conversations(), [])


if __name__ == "__main__":
    unittest.main()
