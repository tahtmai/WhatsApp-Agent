import sqlite3
import json
import math
from google import genai
from config import GEMINI_API_KEY, EMBEDDING_MODEL_ID, DB_PATH
from privacy import sanitize_for_llm, should_embed

WINDOW_SIZE = 4
WINDOW_STRIDE = 2

# Connect to a local SQLite database file (created automatically inside brain/)
conn = sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db(db_conn: sqlite3.Connection) -> None:
    """Initialize required SQLite tables on the given connection."""
    db_conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL,
            sender TEXT NOT NULL,
            text TEXT NOT NULL,
            embedding TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db_conn.execute("""
        CREATE TABLE IF NOT EXISTS contacts (
            chat_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            facts TEXT DEFAULT ''
        )
    """)
    db_conn.execute("""
        CREATE TABLE IF NOT EXISTS memory_windows (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL,
            start_msg_id INTEGER NOT NULL,
            end_msg_id INTEGER NOT NULL,
            window_text TEXT NOT NULL,
            embedding TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db_conn.commit()


init_db(conn)

# Initialize Gemini client if GEMINI_API_KEY is set
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def get_embedding(text: str) -> list[float] | None:
    """Converts text into a numeric vector so we can search older memories by meaning."""
    if not gemini_client:
        return None
    try:
        res = gemini_client.models.embed_content(
            model=EMBEDDING_MODEL_ID,
            contents=text
        )
        return res.embeddings[0].values
    except Exception:
        return None


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    return dot / (norm1 * norm2) if norm1 and norm2 else 0.0


def _maybe_save_memory_window(chat_id: str) -> None:
    """Embed a rolling conversation window of WINDOW_SIZE messages every WINDOW_STRIDE messages."""
    last_row = conn.execute(
        "SELECT COALESCE(MAX(end_msg_id), 0) FROM memory_windows WHERE chat_id = ?",
        (chat_id,),
    ).fetchone()
    last_end_id = last_row[0] if last_row else 0

    new_count = conn.execute(
        "SELECT COUNT(*) FROM messages WHERE chat_id = ? AND id > ?",
        (chat_id, last_end_id),
    ).fetchone()[0]
    if new_count < WINDOW_STRIDE:
        return

    rows = conn.execute(
        "SELECT id, sender, text FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
        (chat_id, WINDOW_SIZE),
    ).fetchall()
    if not rows:
        return

    ordered = list(reversed(rows))
    start_msg_id = ordered[0][0]
    end_msg_id = ordered[-1][0]
    window_text = "\n".join(f"{sender}: {text}" for _, sender, text in ordered)
    emb = get_embedding(sanitize_for_llm(window_text))
    if not emb:
        return

    conn.execute(
        "INSERT INTO memory_windows (chat_id, start_msg_id, end_msg_id, window_text, embedding) "
        "VALUES (?, ?, ?, ?, ?)",
        (chat_id, start_msg_id, end_msg_id, window_text, json.dumps(emb)),
    )


def save_message(chat_id: str, sender: str, text: str, contact_name: str | None = None):
    """Saves a message to short-term history and embeds rolling conversation windows for long-term memory."""
    conn.execute(
        "INSERT INTO messages (chat_id, sender, text, embedding) VALUES (?, ?, ?, ?)",
        (chat_id, sender, text, None)
    )
    if contact_name and contact_name != "Unknown":
        conn.execute(
            "INSERT INTO contacts (chat_id, name) VALUES (?, ?) "
            "ON CONFLICT(chat_id) DO UPDATE SET name = excluded.name",
            (chat_id, contact_name)
        )
    if should_embed(chat_id, text):
        _maybe_save_memory_window(chat_id)
    conn.commit()


def get_chat_context(chat_id: str, query: str, recent_limit: int = 12, top_k: int = 4) -> dict:
    """Loads recent messages, stored contact facts, and relevant older memories ONLY for chat_id."""
    # 1. Recent conversation window (exact order)
    rows = conn.execute(
        "SELECT id, sender, text FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
        (chat_id, recent_limit)
    ).fetchall()
    recent_ids = {r[0] for r in rows}
    recent_history = "\n".join([f"{r[1]}: {r[2]}" for r in reversed(rows)])

    # 2. Contact profile & saved facts
    contact_row = conn.execute(
        "SELECT name, facts FROM contacts WHERE chat_id = ?",
        (chat_id,)
    ).fetchone()
    contact_name = contact_row[0] if contact_row else "Unknown"
    contact_facts = contact_row[1] if contact_row else ""

    # 3. Long-term semantic search across older conversation windows in THIS chat only
    relevant_memories = []
    query_emb = get_embedding(sanitize_for_llm(query))
    if query_emb:
        window_rows = conn.execute(
            "SELECT start_msg_id, end_msg_id, window_text, embedding FROM memory_windows WHERE chat_id = ?",
            (chat_id,),
        ).fetchall()
        scored = []
        for start_id, end_id, window_text, emb_json in window_rows:
            if start_id in recent_ids and end_id in recent_ids:
                continue
            score = cosine_similarity(query_emb, json.loads(emb_json))
            if score > 0.45:
                scored.append((score, window_text))

        # Fallback for any legacy single-message embeddings created before windowing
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

        scored.sort(reverse=True, key=lambda x: x[0])
        relevant_memories = [item[1] for item in scored[:top_k]]

    return {
        "name": contact_name,
        "facts": contact_facts,
        "recent_history": recent_history,
        "long_term_memories": "\n".join(relevant_memories)
    }


def list_contacts() -> list[tuple[str, str, str]]:
    return conn.execute("SELECT chat_id, name, facts FROM contacts").fetchall()


def update_contact_facts(chat_id: str, fact: str, contact_name: str | None = None) -> str:
    """Append a fact to a contact's stored facts (deduplicated) and return the updated facts."""
    cleaned = fact.strip()
    row = conn.execute(
        "SELECT name, facts FROM contacts WHERE chat_id = ?",
        (chat_id,),
    ).fetchone()
    existing_facts = [f.strip() for f in (row[1] if row else "").split(";") if f.strip()]
    if cleaned and cleaned not in existing_facts:
        existing_facts.append(cleaned)
    merged = "; ".join(existing_facts)

    name_to_use = contact_name or (row[0] if row else "Unknown")
    conn.execute(
        "INSERT INTO contacts (chat_id, name, facts) VALUES (?, ?, ?) "
        "ON CONFLICT(chat_id) DO UPDATE SET facts = excluded.facts",
        (chat_id, name_to_use, merged),
    )
    conn.commit()
    return merged


if __name__ == "__main__":
    save_message("test_rahul@lid", "Rahul", "Bhai let's play carrom this Friday at my place", "Rahul")
    save_message("test_rahul@lid", "Me", "Done, I will bring my striker")
    ctx = get_chat_context("test_rahul@lid", "carrom plans")
    print("Memory test passed:", ctx)
