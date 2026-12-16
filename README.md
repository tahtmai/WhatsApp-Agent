# WhatsApp Agent

A personal two-service WhatsApp assistant:
- **`gateway/` (Node.js + Baileys + Express):** Connects to WhatsApp Web, forwards incoming 1-on-1 messages to the Python brain, and exposes `/send` on `127.0.0.1:3000`.
- **`brain/` (Python + FastAPI + Gemini + SQLite):** Stores per-chat conversation history, contact facts, and semantic embeddings in `brain/agent_memory.db`, scrubs PII before calling Gemini, and auto-replies when confident (ignoring uncertain messages).

## Setup

1. **Create `.env`** from `.env.example` in the repository root:
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in:
   - `GEMINI_API_KEY`: Your Google Gemini API key.
   - `INTERNAL_API_SECRET`: Any strong random shared secret (used to authenticate `gateway` ↔ `brain` requests).
   - `WHATSAPP_PHONE_NUMBER`: Your WhatsApp number with country code (no `+`).
   - `MY_SELF_CHAT`: *(Optional)* Your WhatsApp Self-Chat JID — leave blank to auto-detect.

2. **Install dependencies**:
   - Gateway:
     ```powershell
     cd gateway
     npm install
     ```
   - Brain:
     ```powershell
     cd brain
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     pip install -r requirements.txt
     ```

## Running

### Option 1: Docker (Recommended)

1. Create `.env` from `.env.example` and fill in your values.
2. Start both services with one command:
   ```powershell
   docker compose up --build
   ```
   On the first run, watch the terminal for `🔑 Enter this Pairing Code on your phone:` and enter the 8-digit code in WhatsApp → Linked Devices. Your session (`gateway/auth_info/`) and database (`brain/data/agent_memory.db`) are saved on your machine across restarts.

### Option 2: Run Locally (Without Docker)

Start both services in separate terminals:

1. **Brain** (`http://127.0.0.1:8000`):
   ```powershell
   cd brain
   .\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
   ```
2. **Gateway** (`http://127.0.0.1:3000`):
   ```powershell
   cd gateway
   npm start
   ```

## Self-Chat Commands

- **Send a proactive message:** Text your Self-Chat (e.g., `Ask Rahul about playing carrom this Friday`).
- **Save a fact about a contact:** `remember Rahul: Lives in Indiranagar`

## Running Tests

- **Brain:**
  ```powershell
  cd brain
  .\.venv\Scripts\python.exe -m unittest discover -s tests -v
  ```
- **Gateway:**
  ```powershell
  cd gateway
  npm test
  ```
