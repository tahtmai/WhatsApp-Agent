from collections import deque
import time
import requests
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from config import MY_SELF_CHAT, GATEWAY_URL, ALLOWED_CHATS, INTERNAL_API_SECRET
from memory import save_message, get_chat_context, list_contacts, update_contact_facts
from privacy import verify_internal_secret
from agent import (
    resolve_contact,
    compose_outreach,
    decide_reply,
)

app = FastAPI()

if not INTERNAL_API_SECRET:
    print("⚠️ WARNING: INTERNAL_API_SECRET is not set. /webhook will reject all requests.")

# Safety guardrails
sent_by_agent: deque[str] = deque(maxlen=1000)  # Bounded echo-prevention cache


class IncomingMsg(BaseModel):
    chat_id: str
    from_me: bool
    message_id: str
    push_name: str
    text: str
    self_chat_id: str = ""


def send_whatsapp(chat_id: str, text: str):
    """Sends a text via the Node.js gateway and tracks its ID so we never loop on it."""
    response = requests.post(
        GATEWAY_URL,
        json={"chat_id": chat_id, "text": text},
        headers={"X-Internal-Secret": INTERNAL_API_SECRET},
        timeout=10,
    )
    response.raise_for_status()
    res = response.json()
    if "message_id" in res and res["message_id"] not in sent_by_agent:
        sent_by_agent.append(res["message_id"])


@app.post("/webhook")
def handle_message(
    msg: IncomingMsg,
    x_internal_secret: str | None = Header(default=None),
):
    if not verify_internal_secret(x_internal_secret):
        raise HTTPException(status_code=401, detail="Unauthorized")

    # 1. Ignore echo events from messages the agent just sent
    if msg.message_id in sent_by_agent:
        return {"status": "ignored_agent_echo"}

    # Ignore group chats (@g.us) and broadcast/status updates
    if msg.chat_id.endswith("@g.us") or "broadcast" in msg.chat_id:
        return {"status": "ignored_group_or_status"}

    # =========================================================================
    # CASE A: Message in YOUR Self-Chat
    # =========================================================================
    self_chat_id = MY_SELF_CHAT or msg.self_chat_id
    if self_chat_id and msg.chat_id == self_chat_id:
        # Subcase A0: Save a fact about a contact ("remember <name>: <fact>")
        if msg.text.lower().startswith("remember ") and ":" in msg.text:
            body = msg.text[len("remember "):]
            contact_hint, fact_text = body.split(":", 1)
            contacts = list_contacts()
            if not contacts:
                send_whatsapp(
                    self_chat_id,
                    "⚠️ No contacts saved in memory yet. Have your friend send you one message first so I learn their chat ID.",
                )
                return {"status": "no_contacts"}

            target = resolve_contact(contacts, contact_hint.strip())
            if not target.get("found"):
                names = ", ".join([c[1] for c in contacts])
                send_whatsapp(self_chat_id, f"❓ Couldn't match that contact. Known contacts: {names}")
                return {"status": "contact_not_found"}

            merged = update_contact_facts(target["chat_id"], fact_text.strip(), target["name"])
            send_whatsapp(self_chat_id, f"🧠 Saved fact for {target['name']}:\n\"{merged}\"")
            return {"status": "fact_saved"}

        # Subcase A1: Proactive command (e.g. "Ask Rahul for playing carrom")
        contacts = list_contacts()
        if not contacts:
            send_whatsapp(
                self_chat_id,
                "⚠️ No contacts saved in memory yet. Have your friend send you one message first so I learn their chat ID."
            )
            return {"status": "no_contacts"}

        target = resolve_contact(contacts, msg.text)

        if not target.get("found"):
            names = ", ".join([c[1] for c in contacts])
            send_whatsapp(self_chat_id, f"❓ Couldn't match that contact. Known contacts: {names}")
            return {"status": "contact_not_found"}

        ctx = get_chat_context(target["chat_id"], msg.text)
        outreach_msg = compose_outreach(
            target["name"],
            msg.text,
            ctx["recent_history"],
            ctx["long_term_memories"],
            ctx["facts"],
        )
        send_whatsapp(target["chat_id"], outreach_msg)
        save_message(target["chat_id"], "Me", outreach_msg)
        send_whatsapp(self_chat_id, f"✅ Messaged {target['name']}:\n\"{outreach_msg}\"")
        return {"status": "proactive_sent"}

    # =========================================================================
    # CASE B: You manually replied to a friend from your phone (record to memory)
    # =========================================================================
    if msg.from_me:
        save_message(msg.chat_id, "Me", msg.text)
        return {"status": "logged_manual_reply"}

    # =========================================================================
    # CASE C: Incoming message from a friend
    # =========================================================================
    if ALLOWED_CHATS and msg.chat_id not in ALLOWED_CHATS:
        save_message(msg.chat_id, msg.push_name, msg.text, msg.push_name)
        return {"status": "saved_not_in_allowlist"}

    save_message(msg.chat_id, msg.push_name, msg.text, msg.push_name)
    ctx = get_chat_context(msg.chat_id, msg.text)

    decision = decide_reply(
        msg.push_name,
        msg.text,
        ctx["recent_history"],
        ctx["long_term_memories"],
        ctx["facts"],
    )

    if decision.get("confident") and decision.get("reply"):
        time.sleep(1.5)  # Small natural pause before replying
        send_whatsapp(msg.chat_id, decision["reply"])
        save_message(msg.chat_id, "Me", decision["reply"])
        print(f"🤖 Auto-replied to {msg.push_name}: {decision['reply']}")
        return {"status": "auto_replied"}

    print(f"🤫 Ignored {msg.push_name}'s message (not confident enough to auto-reply).")
    return {"status": "ignored_not_confident"}
