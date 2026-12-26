# =============================================================================
# server.py — FastAPI Webhook Server (The Brain's Front Door)
# =============================================================================
# This server listens for incoming WhatsApp messages forwarded by the Node.js
# gateway (`gateway/index.js`) on POST `/webhook`.
#
# It handles three main situations:
#   - CASE A: You typed a command in your own Self-Chat ("remember ...", "ask Rahul ...")
#   - CASE B: You manually replied to a friend from your phone (just save to memory)
#   - CASE C: A friend messaged you (save, debounce rapid texts, auto-reply if confident)
# =============================================================================

from collections import deque
import threading
import time
import requests
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from config import MY_SELF_CHAT, GATEWAY_URL, ALLOWED_CHATS, INTERNAL_API_SECRET, DEBOUNCE_SECONDS
from memory import save_message, get_chat_context, list_contacts, update_contact_facts
from privacy import verify_internal_secret
from agent import (
    resolve_contact,
    compose_outreach,
    decide_reply,
    extract_facts,
)

# Create the FastAPI web application instance.
app = FastAPI()

# Warn loudly on startup if the shared secret is missing (since /webhook will reject everything).
if not INTERNAL_API_SECRET:
    print("⚠️ WARNING: INTERNAL_API_SECRET is not set. /webhook will reject all requests.")

# -----------------------------------------------------------------------------
# Safety & Concurrency State
# -----------------------------------------------------------------------------
# Stores the IDs of the last 1,000 messages that THIS agent sent.
# When WhatsApp echoes our own sent message back to us, we recognize its ID and ignore it
# so the bot never gets stuck replying to itself in an infinite loop.
sent_by_agent: deque[str] = deque(maxlen=1000)

# Thread lock so two simultaneous webhook calls can safely modify `_pending_batches`.
_debounce_lock = threading.Lock()

# Tracks rapid consecutive messages waiting to be combined for each friend:
#   chat_id -> {"push_name": str, "texts": list[str], "timer": threading.Timer}
_pending_batches: dict[str, dict] = {}


class IncomingMsg(BaseModel):
    """
    Defines the exact JSON shape the Node.js gateway sends to `/webhook`.
    FastAPI automatically validates incoming requests against this structure.
    """
    chat_id: str          # WhatsApp ID of the conversation (e.g. "rahul@lid")
    from_me: bool         # True if sent from your WhatsApp account, False if from a friend
    message_id: str       # Unique ID assigned by WhatsApp to this message
    push_name: str        # Sender's WhatsApp display name
    text: str             # The text content of the message
    self_chat_id: str = ""  # Your own Self-Chat ID (auto-detected by the gateway)


def send_whatsapp(chat_id: str, text: str):
    """
    Ask the Node.js gateway (`POST /send`) to actually send a WhatsApp message.
    Also records the returned `message_id` in `sent_by_agent` so we ignore its echo later.
    """
    response = requests.post(
        GATEWAY_URL,
        json={"chat_id": chat_id, "text": text},
        headers={"X-Internal-Secret": INTERNAL_API_SECRET},  # Prove we are the real brain
        timeout=10,
    )
    # Raise an exception immediately if the gateway returned an HTTP error (e.g. 401 or 500).
    response.raise_for_status()

    # Parse the gateway's JSON response and remember the sent message ID.
    res = response.json()
    if "message_id" in res and res["message_id"] not in sent_by_agent:
        sent_by_agent.append(res["message_id"])


def _auto_extract_and_save_facts(
    chat_id: str, push_name: str, recent_history: str, existing_facts: str
) -> None:
    """
    Background-style "best effort" helper: ask Gemini if there are any new lasting
    facts about this friend in the recent chat, and save them to SQLite.
    If anything goes wrong here, we just log a warning so it never breaks replying.
    """
    try:
        new_facts = extract_facts(push_name, recent_history, existing_facts)
        for fact in new_facts:
            update_contact_facts(chat_id, fact, push_name)
    except Exception as err:
        print(f"⚠️ Fact extraction skipped for {push_name}: {err}")


def _process_friend_batch(chat_id: str, push_name: str, combined_text: str) -> str:
    """
    Take a friend's message (or several rapid messages combined into one),
    load their chat memory, ask the AI whether to auto-reply, send the reply
    if confident, and learn any new durable facts from the conversation.
    """
    # 1. Fetch recent messages, saved contact facts, and relevant older memory windows.
    ctx = get_chat_context(chat_id, combined_text)

    # 2. Ask Gemini if it is safe & confident enough to reply automatically.
    decision = decide_reply(
        push_name,
        combined_text,
        ctx["recent_history"],
        ctx["long_term_memories"],
        ctx["facts"],
    )

    # 3. Only send a message if the AI said BOTH confident=True AND produced a non-empty reply.
    if decision.get("confident") and decision.get("reply"):
        time.sleep(1.5)  # Small human-like pause so replies don't look instant/robotic
        send_whatsapp(chat_id, decision["reply"])
        save_message(chat_id, "Me", decision["reply"])
        print(f"🤖 Auto-replied to {push_name}: {decision['reply']}")
        status = "auto_replied"
    else:
        print(f"🤫 Ignored {push_name}'s message (not confident enough to auto-reply).")
        status = "ignored_not_confident"

    # 4. Try to learn any new lasting facts about this friend from the conversation.
    _auto_extract_and_save_facts(chat_id, push_name, ctx["recent_history"], ctx["facts"])
    return status


def _flush_friend_batch(chat_id: str) -> None:
    """
    Runs automatically when a friend stops texting for `DEBOUNCE_SECONDS`.
    Pulls all their queued rapid texts out of `_pending_batches`, joins them with
    newlines, and processes them together as one single message.
    """
    # Lock briefly while removing this chat's batch from the shared dictionary.
    with _debounce_lock:
        batch = _pending_batches.pop(chat_id, None)

    # If another thread already processed/cleared it, do nothing.
    if not batch:
        return

    # Combine ["Hey", "Free tonight?"] -> "Hey\nFree tonight?"
    combined_text = "\n".join(batch["texts"])
    _process_friend_batch(chat_id, batch["push_name"], combined_text)


@app.post("/webhook")
def handle_message(
    msg: IncomingMsg,
    x_internal_secret: str | None = Header(default=None),
):
    """
    Main endpoint called by the Node.js gateway for every new WhatsApp text message.
    """
    # 0. Security check: reject anyone who doesn't send the exact shared secret header.
    if not verify_internal_secret(x_internal_secret):
        raise HTTPException(status_code=401, detail="Unauthorized")

    # 1. Echo prevention: ignore messages that THIS agent just sent itself.
    if msg.message_id in sent_by_agent:
        return {"status": "ignored_agent_echo"}

    # 2. Scope safety: ignore WhatsApp group chats (`@g.us`) and status/broadcast updates.
    if msg.chat_id.endswith("@g.us") or "broadcast" in msg.chat_id:
        return {"status": "ignored_group_or_status"}

    # =========================================================================
    # CASE A: Message in YOUR Self-Chat (commands from you to your bot)
    # =========================================================================
    # Prefer the configured MY_SELF_CHAT from `.env`; otherwise use what the gateway detected.
    self_chat_id = MY_SELF_CHAT or msg.self_chat_id
    if self_chat_id and msg.chat_id == self_chat_id:
        # Subcase A0: Manual memory command — e.g. "remember Rahul: lives in Indiranagar"
        if msg.text.lower().startswith("remember ") and ":" in msg.text:
            # Strip the word "remember " from the start.
            body = msg.text[len("remember "):]
            # Split at the first colon into who ("Rahul") and what ("lives in Indiranagar").
            contact_hint, fact_text = body.split(":", 1)

            contacts = list_contacts()
            if not contacts:
                send_whatsapp(
                    self_chat_id,
                    "⚠️ No contacts saved in memory yet. Have your friend send you one message first so I learn their chat ID.",
                )
                return {"status": "no_contacts"}

            # Ask Gemini which known contact matches `contact_hint`.
            target = resolve_contact(contacts, contact_hint.strip())
            if not target.get("found"):
                names = ", ".join([c[1] for c in contacts])
                send_whatsapp(self_chat_id, f"❓ Couldn't match that contact. Known contacts: {names}")
                return {"status": "contact_not_found"}

            # Save the fact (deduplicated) and confirm back to you in Self-Chat.
            merged = update_contact_facts(target["chat_id"], fact_text.strip(), target["name"])
            send_whatsapp(self_chat_id, f"🧠 Saved fact for {target['name']}:\n\"{merged}\"")
            return {"status": "fact_saved"}

        # Subcase A1: Proactive outreach command — e.g. "Ask Rahul for playing carrom"
        contacts = list_contacts()
        if not contacts:
            send_whatsapp(
                self_chat_id,
                "⚠️ No contacts saved in memory yet. Have your friend send you one message first so I learn their chat ID."
            )
            return {"status": "no_contacts"}

        # Ask Gemini which saved friend your command refers to.
        target = resolve_contact(contacts, msg.text)

        if not target.get("found"):
            names = ", ".join([c[1] for c in contacts])
            send_whatsapp(self_chat_id, f"❓ Couldn't match that contact. Known contacts: {names}")
            return {"status": "contact_not_found"}

        # Load that friend's chat context so the drafted message sounds natural and informed.
        ctx = get_chat_context(target["chat_id"], msg.text)
        outreach_msg = compose_outreach(
            target["name"],
            msg.text,
            ctx["recent_history"],
            ctx["long_term_memories"],
            ctx["facts"],
        )

        # Send the drafted message to the friend, save it to memory, and confirm in Self-Chat.
        send_whatsapp(target["chat_id"], outreach_msg)
        save_message(target["chat_id"], "Me", outreach_msg)
        send_whatsapp(self_chat_id, f"✅ Messaged {target['name']}:\n\"{outreach_msg}\"")
        return {"status": "proactive_sent"}

    # =========================================================================
    # CASE B: You manually replied to a friend from your phone
    # =========================================================================
    # Just record what you typed into memory so the bot learns your style & context.
    if msg.from_me:
        save_message(msg.chat_id, "Me", msg.text)
        return {"status": "logged_manual_reply"}

    # =========================================================================
    # CASE C: Incoming message from a friend
    # =========================================================================
    # If an allowlist is set and this friend is NOT in it, save the message for memory
    # but do NOT auto-reply to them.
    if ALLOWED_CHATS and msg.chat_id not in ALLOWED_CHATS:
        save_message(msg.chat_id, msg.push_name, msg.text, msg.push_name)
        return {"status": "saved_not_in_allowlist"}

    # Save the incoming friend message to SQLite right away.
    save_message(msg.chat_id, msg.push_name, msg.text, msg.push_name)

    # If debouncing is disabled (e.g. set to 0 in tests or `.env`), process immediately.
    if DEBOUNCE_SECONDS <= 0:
        status = _process_friend_batch(msg.chat_id, msg.push_name, msg.text)
        return {"status": status}

    # Otherwise, debounce: wait `DEBOUNCE_SECONDS` in case the friend sends another quick text.
    with _debounce_lock:
        existing = _pending_batches.get(msg.chat_id)
        if existing:
            # Cancel the previous countdown timer and add this new message to the batch.
            existing["timer"].cancel()
            existing["texts"].append(msg.text)
            existing["push_name"] = msg.push_name
            texts = existing["texts"]
        else:
            # First message in a new batch for this friend.
            texts = [msg.text]

        # Start a fresh timer that will call `_flush_friend_batch` after the quiet window.
        timer = threading.Timer(DEBOUNCE_SECONDS, _flush_friend_batch, args=[msg.chat_id])
        timer.daemon = True  # Allows Python to exit cleanly even if a timer is still waiting
        _pending_batches[msg.chat_id] = {
            "push_name": msg.push_name,
            "texts": texts,
            "timer": timer,
        }
        timer.start()

    return {"status": "queued_for_debounce"}
