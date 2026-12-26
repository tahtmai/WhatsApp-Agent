# =============================================================================
# config.py — Central Settings & Environment Variable Loader
# =============================================================================
# This file reads settings from the project's `.env` file (or from your
# computer/Docker environment variables) and makes them available to every
# other Python file in `brain/`.
# =============================================================================

import os
from pathlib import Path

# BASE_DIR is the folder containing this file (`brain/`).
# Using Path(__file__).resolve() ensures this works no matter which folder
# you run Python from.
BASE_DIR = Path(__file__).resolve().parent

# ROOT_DIR is the main project folder one level above `brain/` (`WhatsApp Agent/`).
ROOT_DIR = BASE_DIR.parent


def _load_env_file(env_path: Path) -> None:
    """
    Read a `.env` file line by line and load its `KEY=VALUE` pairs into
    `os.environ` (Python's built-in dictionary of environment variables).

    If a variable is already set in the terminal or Docker, we do NOT overwrite it
    so real environment variables always win over the local `.env` file.
    """
    # If the `.env` file doesn't exist (for example in Docker where vars are injected directly),
    # simply do nothing and return early.
    if not env_path.is_file():
        return

    # Read the entire `.env` file as text and loop through each line.
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        # Remove extra spaces at the start and end of the line.
        line = raw_line.strip()

        # Skip blank lines, comment lines starting with `#`, or lines without an `=`.
        if not line or line.startswith("#") or "=" not in line:
            continue

        # Split only on the FIRST `=` so values that contain `=` (like secrets/URLs) stay intact.
        key, value = line.split("=", 1)

        # Clean up whitespace around the key name.
        key = key.strip()

        # Clean up whitespace and remove surrounding double or single quotes from the value.
        value = value.strip().strip('"').strip("'")

        # Only store the variable if it has a valid name AND wasn't already set.
        if key and key not in os.environ:
            os.environ[key] = value


# Immediately load `<project-root>/.env` as soon as config.py is imported.
_load_env_file(ROOT_DIR / ".env")

# -----------------------------------------------------------------------------
# Gemini AI API configuration
# -----------------------------------------------------------------------------
# Secret API key used to talk to Google Gemini (None if not configured).
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

# Which Gemini model writes replies, resolves contacts, and extracts facts.
MODEL_ID = os.environ.get("GEMINI_MODEL_ID", "gemini-3.8-flash")

# Which Gemini model converts text into numeric vectors ("embeddings") for memory search.
EMBEDDING_MODEL_ID = os.environ.get("GEMINI_EMBEDDING_MODEL_ID", "gemini-embedding-001")

# -----------------------------------------------------------------------------
# WhatsApp / Node.js Gateway configuration
# -----------------------------------------------------------------------------
# Your own WhatsApp "Self-Chat" ID (e.g. "1234567890@lid") where you type commands to the bot.
# If left empty, the gateway tries to detect it automatically from your WhatsApp account.
MY_SELF_CHAT = os.environ.get("MY_SELF_CHAT", "")

# URL of the local Node.js WhatsApp gateway endpoint that actually sends messages.
GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://127.0.0.1:3000/send")

# Shared secret password sent in the `X-Internal-Secret` header so random local apps
# cannot pretend to be the gateway or send fake WhatsApp messages.
INTERNAL_API_SECRET = os.environ.get("INTERNAL_API_SECRET", "")

# -----------------------------------------------------------------------------
# Optional allowlist of chats the bot is allowed to auto-reply to
# -----------------------------------------------------------------------------
# Reads a comma-separated list of chat IDs from `.env` (e.g. "rahul@lid,priya@lid").
_raw_allowed = os.environ.get("ALLOWED_CHATS", "")

# Turns that string into a clean Python list, ignoring blanks.
# If this list is empty `[]`, the bot is allowed to reply to ALL 1-on-1 chats.
ALLOWED_CHATS: list[str] = [c.strip() for c in _raw_allowed.split(",") if c.strip()]

# -----------------------------------------------------------------------------
# Message debouncing window (in seconds)
# -----------------------------------------------------------------------------
# People often send 2-3 quick texts in a row ("hey" / "u free?" / "dinner tonight?").
# Waiting this many seconds lets us group those rapid texts together and send ONE smart reply.
DEBOUNCE_SECONDS = float(os.environ.get("DEBOUNCE_SECONDS", "6"))

# -----------------------------------------------------------------------------
# Local SQLite database file path
# -----------------------------------------------------------------------------
# Where all chat messages, contact facts, and memory windows are saved on disk.
# Defaults to `brain/agent_memory.db`, regardless of what directory you run the app from.
DB_PATH = os.environ.get("DB_PATH", str(BASE_DIR / "agent_memory.db"))

# Make sure the parent folder for the database file exists before SQLite tries to open it.
Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
