import sqlite3
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import memory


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


class TestMemory(unittest.TestCase):
    def setUp(self):
        self.orig_conn = memory.conn
        memory.conn = _make_in_memory_db()

    def tearDown(self):
        memory.conn.close()
        memory.conn = self.orig_conn

    def test_save_and_get_chat_context_isolated(self):
        with patch.object(memory, "get_embedding", return_value=None):
            memory.save_message("rahul@lid", "Rahul", "Hey, carrom tonight?", "Rahul")
            memory.save_message("priya@lid", "Priya", "Different chat", "Priya")

            ctx = memory.get_chat_context("rahul@lid", "carrom")

        self.assertEqual(ctx["name"], "Rahul")
        self.assertEqual(ctx["recent_history"], "Rahul: Hey, carrom tonight?")
        self.assertNotIn("Priya", ctx["recent_history"])

    def test_update_contact_facts_deduplicates(self):
        with patch.object(memory, "get_embedding", return_value=None):
            memory.save_message("rahul@lid", "Rahul", "Hi", "Rahul")

        merged1 = memory.update_contact_facts("rahul@lid", "Lives in Indiranagar")
        merged2 = memory.update_contact_facts("rahul@lid", "Lives in Indiranagar")
        merged3 = memory.update_contact_facts("rahul@lid", "Plays carrom on Fridays")

        self.assertEqual(merged1, "Lives in Indiranagar")
        self.assertEqual(merged2, "Lives in Indiranagar")
        self.assertEqual(merged3, "Lives in Indiranagar; Plays carrom on Fridays")

        ctx = memory.get_chat_context("rahul@lid", "hi")
        self.assertEqual(ctx["facts"], "Lives in Indiranagar; Plays carrom on Fridays")


if __name__ == "__main__":
    unittest.main()
