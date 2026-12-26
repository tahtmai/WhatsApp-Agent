# =============================================================================
# test_memory.py — Unit Tests for SQLite Memory & Window Embeddings
# =============================================================================
# Uses a temporary in-memory SQLite database so tests never touch your real
# `brain/agent_memory.db` file and run fast without calling the real Gemini API.
# =============================================================================

import sqlite3
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# Add the `brain/` folder to Python's import path so we can `import memory`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import memory


def _make_in_memory_db() -> sqlite3.Connection:
    """Create a fresh, empty SQLite database in RAM with the required tables."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    memory.init_db(conn)
    return conn


class TestMemory(unittest.TestCase):
    def setUp(self):
        """Before each test: swap the real DB connection for a clean RAM database."""
        self.orig_conn = memory.conn
        memory.conn = _make_in_memory_db()

    def tearDown(self):
        """After each test: close the temp DB and restore the original connection."""
        memory.conn.close()
        memory.conn = self.orig_conn

    def test_save_and_get_chat_context_isolated(self):
        """Make sure messages from Priya never leak into Rahul's chat context."""
        # Fake `get_embedding` so this test doesn't make any network calls to Gemini.
        with patch.object(memory, "get_embedding", return_value=None):
            memory.save_message("rahul@lid", "Rahul", "Hey, carrom tonight?", "Rahul")
            memory.save_message("priya@lid", "Priya", "Different chat", "Priya")

            ctx = memory.get_chat_context("rahul@lid", "carrom")

        self.assertEqual(ctx["name"], "Rahul")
        self.assertEqual(ctx["recent_history"], "Rahul: Hey, carrom tonight?")
        self.assertNotIn("Priya", ctx["recent_history"])

    def test_update_contact_facts_deduplicates(self):
        """Make sure adding the exact same fact twice does not create duplicates."""
        with patch.object(memory, "get_embedding", return_value=None):
            memory.save_message("rahul@lid", "Rahul", "Hi", "Rahul")

        # Save the same fact twice, then a second different fact.
        merged1 = memory.update_contact_facts("rahul@lid", "Lives in Indiranagar")
        merged2 = memory.update_contact_facts("rahul@lid", "Lives in Indiranagar")
        merged3 = memory.update_contact_facts("rahul@lid", "Plays carrom on Fridays")

        self.assertEqual(merged1, "Lives in Indiranagar")
        self.assertEqual(merged2, "Lives in Indiranagar")
        self.assertEqual(merged3, "Lives in Indiranagar; Plays carrom on Fridays")

        # Verify the saved facts come back when loading Rahul's chat context.
        ctx = memory.get_chat_context("rahul@lid", "hi")
        self.assertEqual(ctx["facts"], "Lives in Indiranagar; Plays carrom on Fridays")

    def test_conversation_window_embeddings_retrieved(self):
        """Verify that older 4-message windows are saved and returned via similarity search."""
        # Return a fixed fake vector `[1.0, 0.0]` so cosine similarity is always 1.0 (exact match).
        with patch.object(memory, "get_embedding", return_value=[1.0, 0.0]):
            memory.save_message("rahul@lid", "Rahul", "Let's play carrom Friday", "Rahul")
            memory.save_message("rahul@lid", "Me", "Sure, I will bring my striker")
            memory.save_message("rahul@lid", "Rahul", "Cool see you at 7pm")
            memory.save_message("rahul@lid", "Me", "Done!")

            # Set recent_limit=1 so the older messages are NOT in recent_history
            # and must be retrieved from `memory_windows`.
            ctx = memory.get_chat_context("rahul@lid", "carrom plans", recent_limit=1)

        self.assertIn("Let's play carrom Friday", ctx["long_term_memories"])
        self.assertIn("Sure, I will bring my striker", ctx["long_term_memories"])


if __name__ == "__main__":
    unittest.main()
