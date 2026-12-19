import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent


def _load_env_file(env_path: Path) -> None:
    """Load key=value pairs from a .env file into os.environ without overwriting existing vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_env_file(ROOT_DIR / ".env")

# Gemini API configuration
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
MODEL_ID = os.environ.get("GEMINI_MODEL_ID", "gemini-3.8-flash")
EMBEDDING_MODEL_ID = os.environ.get("GEMINI_EMBEDDING_MODEL_ID", "gemini-embedding-001")

# WhatsApp / Gateway configuration
MY_SELF_CHAT = os.environ.get("MY_SELF_CHAT", "")
GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://127.0.0.1:3000/send")
INTERNAL_API_SECRET = os.environ.get("INTERNAL_API_SECRET", "")

# Optional safety allowlist: comma-separated chat_ids in env, or empty [] to allow all 1-on-1 chats.
_raw_allowed = os.environ.get("ALLOWED_CHATS", "")
ALLOWED_CHATS: list[str] = [c.strip() for c in _raw_allowed.split(",") if c.strip()]

# Message debouncing window (seconds) to combine rapid consecutive texts from the same sender
DEBOUNCE_SECONDS = float(os.environ.get("DEBOUNCE_SECONDS", "6"))

# Local SQLite memory database path (anchored to brain/ regardless of CWD, overridable for Docker)
DB_PATH = os.environ.get("DB_PATH", str(BASE_DIR / "agent_memory.db"))
Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
