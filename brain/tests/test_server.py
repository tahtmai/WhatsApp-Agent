# =============================================================================
# test_server.py — Unit Tests for the FastAPI `/webhook` Server
# =============================================================================
# Tests authentication, group-message filtering, confident auto-replies,
# staying silent when unsure, and debouncing multiple rapid texts into one.
# Uses fake/mocked AI and WhatsApp calls plus an in-memory SQLite database.
# =============================================================================

import sqlite3
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

# Add the `brain/` folder to Python's import path so we can import server modules.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import memory
import privacy
import server


def _make_in_memory_db() -> sqlite3.Connection:
    """Create a fresh, empty SQLite database in RAM for each test run."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    memory.init_db(conn)
    return conn


class TestServerWebhook(unittest.TestCase):
    def setUp(self):
        """Reset database, secrets, debounce timers, and test client before each test."""
        self.orig_conn = memory.conn
        memory.conn = _make_in_memory_db()

        self.orig_secret = privacy.INTERNAL_API_SECRET
        privacy.INTERNAL_API_SECRET = "test-secret"
        server.INTERNAL_API_SECRET = "test-secret"

        # Turn off debouncing by default so tests run immediately unless testing debounce.
        self.orig_debounce = server.DEBOUNCE_SECONDS
        server.DEBOUNCE_SECONDS = 0

        # Clear echo cache and cancel any leftover debounce timers.
        server.sent_by_agent.clear()
        with server._debounce_lock:
            for batch in server._pending_batches.values():
                batch["timer"].cancel()
            server._pending_batches.clear()

        # FastAPI's built-in client lets us send fake HTTP requests without running uvicorn.
        self.client = TestClient(server.app)

    def tearDown(self):
        """Clean up timers and restore original settings/DB after each test."""
        with server._debounce_lock:
            for batch in server._pending_batches.values():
                batch["timer"].cancel()
            server._pending_batches.clear()
        server.DEBOUNCE_SECONDS = self.orig_debounce
        memory.conn.close()
        memory.conn = self.orig_conn
        privacy.INTERNAL_API_SECRET = self.orig_secret
        server.INTERNAL_API_SECRET = self.orig_secret

    def test_rejects_missing_or_invalid_secret(self):
        """Requests without `X-Internal-Secret` must return HTTP 401 Unauthorized."""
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
        """Messages from group chats (`@g.us`) should be ignored safely."""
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
        """When Gemini returns confident=True, send the reply and save extracted facts."""
        sent_calls = []

        # Record outgoing messages instead of actually calling the Node.js gateway.
        def fake_send(chat_id, text):
            sent_calls.append((chat_id, text))

        with (
            patch.object(memory, "get_embedding", return_value=None),
            patch.object(server, "send_whatsapp", side_effect=fake_send),
            patch.object(server.time, "sleep", return_value=None),  # Skip the 1.5s human pause
            patch.object(server, "extract_facts", return_value=["Lives in Indiranagar"]),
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

            # Confirm the extracted fact was saved into Rahul's contact record.
            ctx = memory.get_chat_context("rahul@lid", "where")
            self.assertIn("Lives in Indiranagar", ctx["facts"])

    def test_ignores_when_not_confident(self):
        """When Gemini returns confident=False, do NOT send any WhatsApp message."""
        sent_calls = []

        def fake_send(chat_id, text):
            sent_calls.append((chat_id, text))

        with (
            patch.object(memory, "get_embedding", return_value=None),
            patch.object(server, "send_whatsapp", side_effect=fake_send),
            patch.object(server, "extract_facts", return_value=[]),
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

    def test_debounces_rapid_messages_into_single_call(self):
        """Two rapid messages from the same friend should trigger only ONE AI call combined."""
        # Use a short 50ms debounce window so the test finishes quickly.
        server.DEBOUNCE_SECONDS = 0.05
        decide_calls = []

        def fake_decide(push_name, latest_msg, recent_history, long_term_memories, facts):
            decide_calls.append(latest_msg)
            return {"confident": False, "reply": ""}

        with (
            patch.object(memory, "get_embedding", return_value=None),
            patch.object(server, "extract_facts", return_value=[]),
            patch.object(server, "decide_reply", side_effect=fake_decide),
        ):
            # Send two quick back-to-back texts from the same chat ID.
            r1 = self.client.post(
                "/webhook",
                headers={"X-Internal-Secret": "test-secret"},
                json={
                    "chat_id": "ameesha@lid",
                    "from_me": False,
                    "message_id": "m10",
                    "push_name": "Dr Ameesha",
                    "text": "Or ho kaha krishu ?",
                },
            )
            r2 = self.client.post(
                "/webhook",
                headers={"X-Internal-Secret": "test-secret"},
                json={
                    "chat_id": "ameesha@lid",
                    "from_me": False,
                    "message_id": "m11",
                    "push_name": "Dr Ameesha",
                    "text": "Kkrh ?",
                },
            )
            self.assertEqual(r1.json()["status"], "queued_for_debounce")
            self.assertEqual(r2.json()["status"], "queued_for_debounce")

            # Wait slightly longer than the 50ms debounce window for the timer to fire.
            time.sleep(0.2)

        # Both texts should have been merged into a single newline-separated call.
        self.assertEqual(len(decide_calls), 1)
        self.assertEqual(decide_calls[0], "Or ho kaha krishu ?\nKkrh ?")


if __name__ == "__main__":
    unittest.main()
