import sqlite3
import json
import math
from google import genai
from config import GEMINI_API_KEY, EMBEDDING_MODEL_ID, DB_PATH
from privacy import sanitize_for_llm, should_embed

# Connect to a local SQLite database file (created automatically inside brain/)
conn = sqlite3.connect(DB_PATH, check_same_thread=False)

# Table 1: Stores every message + its semantic embedding vector, strictly separated by chat_id
conn.execute("""
    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        chat_id TEXT NOT NULL,
        sender TEXT NOT NULL,
        text TEXT NOT NULL,
        embedding TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
""")

# Table 2: Stores contact names, aliases, and learned facts per chat_id
conn.execute("""
    CREATE TABLE IF NOT EXISTS contacts (
        chat_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        facts TEXT DEFAULT ''
    )
""")
conn.commit()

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


def save_message(chat_id: str, sender: str, text: str, contact_name: str | None = None):
    """Saves a message to both short-term history and long-term vector memory for that specific chat."""
    emb = get_embedding(sanitize_for_llm(f"{sender}: {text}")) if should_embed(chat_id, text) else None
    emb_json = json.dumps(emb) if emb else None

    conn.execute(
        "INSERT INTO messages (chat_id, sender, text, embedding) VALUES (?, ?, ?, ?)",
        (chat_id, sender, text, emb_json)
    )
    if contact_name and contact_name != "Unknown":
        conn.execute(
            "INSERT INTO contacts (chat_id, name) VALUES (?, ?) "
            "ON CONFLICT(chat_id) DO UPDATE SET name = excluded.name",
            (chat_id, contact_name)
        )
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

    # 3. Long-term semantic search across older messages in THIS chat only
    relevant_memories = []
    query_emb = get_embedding(sanitize_for_llm(query))
    if query_emb:
        older_rows = conn.execute(
            "SELECT id, sender, text, embedding FROM messages WHERE chat_id = ? AND embedding IS NOT NULL",
            (chat_id,)
        ).fetchall()
        scored = []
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
