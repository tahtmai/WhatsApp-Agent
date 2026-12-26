# =============================================================================
# memory.py — Local SQLite Memory & Semantic Search
# =============================================================================
# This file is the agent's "memory". It stores:
#   1. `messages`       — Every raw chat message (for short-term recent context).
#   2. `contacts`       — Saved contact names and durable facts about each person.
#   3. `memory_windows` — Chunks of older messages converted into numeric vectors
#                         ("embeddings") so the agent can search past chats by meaning.
#
# IMPORTANT: All queries filter by `chat_id`, so one friend's memories NEVER
# leak into another friend's conversation.
# =============================================================================

import sqlite3
import json
import math
from google import genai
from config import GEMINI_API_KEY, EMBEDDING_MODEL_ID, DB_PATH
from privacy import sanitize_for_llm, should_embed

# How many consecutive messages go into a single long-term memory chunk ("window").
WINDOW_SIZE = 4

# Save a new overlapping memory window after every 2 new messages.
# Overlapping chunks make sure a topic split across messages still stays together.
WINDOW_STRIDE = 2

# Open a connection to the local SQLite database file (created automatically if missing).
# `check_same_thread=False` allows FastAPI's worker threads and debounce timers to share it.
conn = sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db(db_conn: sqlite3.Connection) -> None:
    """
    Create the three required database tables if they don't already exist.
    Safe to run every time the server starts.
    """
    # Table 1: Stores every individual message sent or received in exact order.
    db_conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,   -- Unique message counter (keeps exact order)
            chat_id TEXT NOT NULL,                  -- WhatsApp ID of the chat (keeps chats isolated)
            sender TEXT NOT NULL,                   -- Who sent it ("Me" or friend's name)
            text TEXT NOT NULL,                     -- Raw text content of the message
            embedding TEXT,                         -- Legacy column for old single-message embeddings
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP  -- When it was saved
        )
    """)

    # Table 2: Stores each contact's display name and long-term facts (separated by `; `).
    db_conn.execute("""
        CREATE TABLE IF NOT EXISTS contacts (
            chat_id TEXT PRIMARY KEY,               -- One unique row per WhatsApp chat
            name TEXT NOT NULL,                     -- Friend's display name (e.g. "Rahul")
            facts TEXT DEFAULT ''                   -- Durable facts (e.g. "Lives in Pune; Likes carrom")
        )
    """)

    # Table 3: Stores rolling 4-message chunks along with their Gemini embedding vectors.
    db_conn.execute("""
        CREATE TABLE IF NOT EXISTS memory_windows (
            id INTEGER PRIMARY KEY AUTOINCREMENT,   -- Unique window ID
            chat_id TEXT NOT NULL,                  -- WhatsApp ID this window belongs to
            start_msg_id INTEGER NOT NULL,          -- ID of the first message in this chunk
            end_msg_id INTEGER NOT NULL,            -- ID of the last message in this chunk
            window_text TEXT NOT NULL,              -- Readable multi-line transcript of the chunk
            embedding TEXT NOT NULL,                -- JSON-encoded list of numbers (the vector)
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP  -- When this window was created
        )
    """)

    # Save the table creation changes to disk.
    db_conn.commit()


# Immediately ensure the database tables exist when memory.py is imported.
init_db(conn)

# Create a Gemini API client if an API key is configured; otherwise keep it None
# so the rest of the code can still save raw messages without crashing.
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def get_embedding(text: str) -> list[float] | None:
    """
    Ask Gemini to convert a piece of text into a list of numbers (a vector/embedding).
    Two sentences with similar meaning will produce vectors that point in a similar direction,
    allowing us to search old memories by *meaning* instead of exact keyword matches.

    Returns None if Gemini isn't configured or if the API call fails.
    """
    # If there is no API key/client, skip embedding gracefully.
    if not gemini_client:
        return None
    try:
        res = gemini_client.models.embed_content(
            model=EMBEDDING_MODEL_ID,
            contents=text
        )
        # Return the numeric vector for the first (and only) text we sent.
        return res.embeddings[0].values
    except Exception:
        # Don't let a temporary network or API error break message saving.
        return None


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """
    Measure how similar two numeric vectors (embeddings) are to each other.
    Returns a score between -1.0 and 1.0:
      - Closer to 1.0  => very similar meaning
      - Closer to 0.0  => unrelated meaning
    """
    # Dot product: multiply matching positions together and add them up.
    dot = sum(a * b for a, b in zip(v1, v2))

    # Lengths (magnitudes) of each vector.
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))

    # Divide dot product by both lengths; guard against dividing by zero.
    return dot / (norm1 * norm2) if norm1 and norm2 else 0.0


def _maybe_save_memory_window(chat_id: str) -> None:
    """
    Check if enough new messages (WINDOW_STRIDE) have arrived in this chat to
    create a new rolling memory window. If yes, bundle the last WINDOW_SIZE
    messages together, scrub PII, embed them, and save to `memory_windows`.
    """
    # Find the ID of the newest message already covered by the last saved window.
    # COALESCE(..., 0) returns 0 if this chat has no saved windows yet.
    last_row = conn.execute(
        "SELECT COALESCE(MAX(end_msg_id), 0) FROM memory_windows WHERE chat_id = ?",
        (chat_id,),
    ).fetchone()
    last_end_id = last_row[0] if last_row else 0

    # Count how many new messages have arrived since that last window ended.
    new_count = conn.execute(
        "SELECT COUNT(*) FROM messages WHERE chat_id = ? AND id > ?",
        (chat_id, last_end_id),
    ).fetchone()[0]

    # Wait until we have at least WINDOW_STRIDE (2) new messages before embedding again.
    if new_count < WINDOW_STRIDE:
        return

    # Grab the most recent WINDOW_SIZE (4) messages (newest first).
    rows = conn.execute(
        "SELECT id, sender, text FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
        (chat_id, WINDOW_SIZE),
    ).fetchall()
    if not rows:
        return

    # Reverse them back into chronological (oldest -> newest) order so the transcript reads naturally.
    ordered = list(reversed(rows))
    start_msg_id = ordered[0][0]
    end_msg_id = ordered[-1][0]

    # Build a readable dialogue string like:
    #   Rahul: Let's play carrom
    #   Me: Sure, Friday at 7
    window_text = "\n".join(f"{sender}: {text}" for _, sender, text in ordered)

    # Scrub sensitive info (OTPs, phone numbers, emails) before sending to Gemini for embedding.
    emb = get_embedding(sanitize_for_llm(window_text))
    if not emb:
        return

    # Save the window transcript and its embedding vector (stored as a JSON string) in SQLite.
    conn.execute(
        "INSERT INTO memory_windows (chat_id, start_msg_id, end_msg_id, window_text, embedding) "
        "VALUES (?, ?, ?, ?, ?)",
        (chat_id, start_msg_id, end_msg_id, window_text, json.dumps(emb)),
    )


def save_message(chat_id: str, sender: str, text: str, contact_name: str | None = None):
    """
    Save a single message to the `messages` table, keep the contact's display name
    up to date, and (if safe) create a rolling long-term memory window when ready.
    """
    # Always store the raw message in short-term chat history.
    # The `embedding` column is left as None because we now embed rolling windows instead.
    conn.execute(
        "INSERT INTO messages (chat_id, sender, text, embedding) VALUES (?, ?, ?, ?)",
        (chat_id, sender, text, None)
    )

    # If we know this person's real name, insert or update their entry in `contacts`.
    # Note: this updates only `name` and preserves any saved `facts`.
    if contact_name and contact_name != "Unknown":
        conn.execute(
            "INSERT INTO contacts (chat_id, name) VALUES (?, ?) "
            "ON CONFLICT(chat_id) DO UPDATE SET name = excluded.name",
            (chat_id, contact_name)
        )

    # Only embed into long-term memory if it's NOT Self-Chat and contains NO sensitive secrets.
    if should_embed(chat_id, text):
        _maybe_save_memory_window(chat_id)

    # Permanently write all changes to the database file.
    conn.commit()


def get_chat_context(chat_id: str, query: str, recent_limit: int = 12, top_k: int = 4) -> dict:
    """
    Gather everything the AI needs to understand a single chat:
      1. The contact's name and saved long-term facts.
      2. The last `recent_limit` messages in chronological order.
      3. Up to `top_k` older memory windows that are semantically similar to `query`.

    Strictly scoped to `chat_id` so memories never cross between people.
    """
    # -------------------------------------------------------------------------
    # 1. Load the most recent messages (short-term memory)
    # -------------------------------------------------------------------------
    rows = conn.execute(
        "SELECT id, sender, text FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
        (chat_id, recent_limit)
    ).fetchall()

    # Track the IDs of recent messages so we don't duplicate them in long-term memories.
    recent_ids = {r[0] for r in rows}

    # Flip back to oldest -> newest and format as "Sender: message".
    recent_history = "\n".join([f"{r[1]}: {r[2]}" for r in reversed(rows)])

    # -------------------------------------------------------------------------
    # 2. Load the contact's saved name and durable facts
    # -------------------------------------------------------------------------
    contact_row = conn.execute(
        "SELECT name, facts FROM contacts WHERE chat_id = ?",
        (chat_id,)
    ).fetchone()
    contact_name = contact_row[0] if contact_row else "Unknown"
    contact_facts = contact_row[1] if contact_row else ""

    # -------------------------------------------------------------------------
    # 3. Search older memory windows by meaning (long-term semantic memory)
    # -------------------------------------------------------------------------
    relevant_memories = []

    # Turn the current incoming message (after scrubbing PII) into a vector.
    query_emb = get_embedding(sanitize_for_llm(query))
    if query_emb:
        # Load all saved memory windows belonging ONLY to this chat.
        window_rows = conn.execute(
            "SELECT start_msg_id, end_msg_id, window_text, embedding FROM memory_windows WHERE chat_id = ?",
            (chat_id,),
        ).fetchall()

        scored = []
        for start_id, end_id, window_text, emb_json in window_rows:
            # Skip windows whose messages are already completely visible in `recent_history`.
            if start_id in recent_ids and end_id in recent_ids:
                continue

            # Compare the current query vector with this older window's vector.
            score = cosine_similarity(query_emb, json.loads(emb_json))

            # Only keep memories that are meaningfully related (threshold 0.45).
            if score > 0.45:
                scored.append((score, window_text))

        # Backwards compatibility: if this chat has no windows yet, check any old
        # single-message embeddings saved before windowing was introduced.
        if not window_rows:
            older_rows = conn.execute(
                "SELECT id, sender, text, embedding FROM messages WHERE chat_id = ? AND embedding IS NOT NULL",
                (chat_id,),
            ).fetchall()
            for msg_id, sender, text, emb_json in older_rows:
                if msg_id in recent_ids:
                    continue
                score = cosine_similarity(query_emb, json.loads(emb_json))
                if score > 0.45:
                    scored.append((score, f"{sender}: {text}"))

        # Rank matches from highest similarity score to lowest, and keep the top `top_k`.
        scored.sort(reverse=True, key=lambda x: x[0])
        relevant_memories = [item[1] for item in scored[:top_k]]

    # Bundle everything into a clean dictionary for the AI prompts in `agent.py`.
    return {
        "name": contact_name,
        "facts": contact_facts,
        "recent_history": recent_history,
        "long_term_memories": "\n".join(relevant_memories)
    }


def list_contacts() -> list[tuple[str, str, str]]:
    """Return every known contact as a list of `(chat_id, name, facts)` tuples."""
    return conn.execute("SELECT chat_id, name, facts FROM contacts").fetchall()


def update_contact_facts(chat_id: str, fact: str, contact_name: str | None = None) -> str:
    """
    Append a new durable fact to a contact's stored facts string (separated by `; `).
    Automatically skips exact duplicates so the facts list stays clean.
    Returns the full merged facts string.
    """
    # Trim extra spaces from the new fact.
    cleaned = fact.strip()

    # Look up whatever name and facts we already have for this chat_id.
    row = conn.execute(
        "SELECT name, facts FROM contacts WHERE chat_id = ?",
        (chat_id,),
    ).fetchone()

    # Split existing semicolon-separated facts into a clean list (ignoring blanks).
    existing_facts = [f.strip() for f in (row[1] if row else "").split(";") if f.strip()]

    # Only add the new fact if it isn't empty and isn't already saved.
    if cleaned and cleaned not in existing_facts:
        existing_facts.append(cleaned)

    # Join all facts back into one string like "Lives in Pune; Likes carrom".
    merged = "; ".join(existing_facts)

    # Keep the provided name if available, otherwise fall back to the existing DB name or "Unknown".
    name_to_use = contact_name or (row[0] if row else "Unknown")

    # Insert a new contact row, or update `facts` if this chat_id already exists.
    conn.execute(
        "INSERT INTO contacts (chat_id, name, facts) VALUES (?, ?, ?) "
        "ON CONFLICT(chat_id) DO UPDATE SET facts = excluded.facts",
        (chat_id, name_to_use, merged),
    )
    conn.commit()
    return merged


# Quick manual test if you run `python brain/memory.py` directly from your terminal.
if __name__ == "__main__":
    save_message("test_rahul@lid", "Rahul", "Bhai let's play carrom this Friday at my place", "Rahul")
    save_message("test_rahul@lid", "Me", "Done, I will bring my striker")
    ctx = get_chat_context("test_rahul@lid", "carrom plans")
    print("Memory test passed:", ctx)
