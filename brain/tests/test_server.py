import sqlite3
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import memory
import privacy
import server


def _make_in_memory_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("""
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL,
            sender TEXT NOT NULL,
            text TEXT NOT NULL,
            embedding TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE contacts (
            chat_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            facts TEXT DEFAULT ''
        )
    """)
    conn.commit()
    return conn


class TestServerWebhook(unittest.TestCase):
    def setUp(self):
        self.orig_conn = memory.conn
        memory.conn = _make_in_memory_db()
        self.orig_secret = privacy.INTERNAL_API_SECRET
        privacy.INTERNAL_API_SECRET = "test-secret"
        server.INTERNAL_API_SECRET = "test-secret"
        server.sent_by_agent.clear()
        self.client = TestClient(server.app)

    def tearDown(self):
        memory.conn.close()
        memory.conn = self.orig_conn
        privacy.INTERNAL_API_SECRET = self.orig_secret
        server.INTERNAL_API_SECRET = self.orig_secret

    def test_rejects_missing_or_invalid_secret(self):
        res = self.client.post(
            "/webhook",
            json={
                "chat_id": "friend@lid",
                "from_me": False,
                "message_id": "m1",
                "push_name": "Friend",
                "text": "Hey",
            },
        )
        self.assertEqual(res.status_code, 401)

    def test_ignores_group_messages(self):
        res = self.client.post(
            "/webhook",
            headers={"X-Internal-Secret": "test-secret"},
            json={
                "chat_id": "12345@g.us",
                "from_me": False,
                "message_id": "m2",
                "push_name": "GroupUser",
                "text": "Hi group",
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ignored_group_or_status")

    def test_auto_replies_when_confident(self):
        sent_calls = []

        def fake_send(chat_id, text):
            sent_calls.append((chat_id, text))

        with (
            patch.object(memory, "get_embedding", return_value=None),
            patch.object(server, "send_whatsapp", side_effect=fake_send),
            patch.object(server.time, "sleep", return_value=None),
            patch.object(
                server,
                "decide_reply",
                return_value={"confident": True, "reply": "Haan bhai sab badhiya!"},
            ),
        ):
            res = self.client.post(
                "/webhook",
                headers={"X-Internal-Secret": "test-secret"},
                json={
                    "chat_id": "rahul@lid",
                    "from_me": False,
                    "message_id": "m3",
                    "push_name": "Rahul",
                    "text": "Aur bhai kya haal?",
                },
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["status"], "auto_replied")
            self.assertEqual(sent_calls, [("rahul@lid", "Haan bhai sab badhiya!")])

    def test_ignores_when_not_confident(self):
        sent_calls = []

        def fake_send(chat_id, text):
            sent_calls.append((chat_id, text))

        with (
            patch.object(memory, "get_embedding", return_value=None),
            patch.object(server, "send_whatsapp", side_effect=fake_send),
            patch.object(
                server,
                "decide_reply",
                return_value={"confident": False, "reply": ""},
            ),
        ):
            res = self.client.post(
                "/webhook",
                headers={"X-Internal-Secret": "test-secret"},
                json={
                    "chat_id": "priya@lid",
                    "from_me": False,
                    "message_id": "m4",
                    "push_name": "Priya",
                    "text": "Dinner tonight?",
                },
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["status"], "ignored_not_confident")
            self.assertEqual(sent_calls, [])


if __name__ == "__main__":
    unittest.main()
