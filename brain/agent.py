# =============================================================================
# agent.py — AI Prompt Builders & Gemini Calls
# =============================================================================
# Every time the bot needs to "think" — deciding whether to reply, writing a
# message in your texting style, figuring out which friend you meant, or
# pulling out long-term facts — it calls one of the functions in this file.
#
# All text is passed through `sanitize_for_llm()` before going to Gemini so
# private details (OTPs, phone numbers, emails, etc.) are scrubbed out first.
# =============================================================================

import json
from google import genai
from google.genai import types
from config import GEMINI_API_KEY, MODEL_ID
from privacy import sanitize_for_llm

# Initialize the Gemini client once when the file loads (or None if the key is missing).
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def _get_client() -> genai.Client:
    """
    Safely return the Gemini client.
    Raises a clear, helpful error message if you forgot to set GEMINI_API_KEY.
    """
    if client is None:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to .env or your environment variables."
        )
    return client


def parse_json_response(raw_text: str) -> dict:
    """
    Parse JSON returned by Gemini into a Python dictionary.
    Sometimes LLMs wrap JSON inside markdown fences like:
        ```json
        {"confident": true}
        ```
    This strips those fences cleanly before calling `json.loads()`.
    """
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        # Drop the opening ```json line and the closing ``` marker.
        cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(cleaned)


def compose_escalated_reply(
    friend_name: str,
    their_msg: str,
    owner_instruction: str,
    recent_history: str,
    contact_facts: str = "",
) -> str:
    """
    Turn a quick raw instruction from YOU into a natural WhatsApp reply to a friend.
    Example:
      - Friend asked: "Are you free at 7pm?"
      - Your instruction: "tell him maybe 8pm after gym"
      - Output: "Bhai 8 baje milte hain gym ke baad!"
    """
    # Only include the "Known facts" line in the prompt if we actually have facts saved.
    facts_block = (
        f"\n    Known facts about {friend_name}: {sanitize_for_llm(contact_facts)}"
        if contact_facts
        else ""
    )

    # Build the instruction prompt sent to Gemini (all user/chat text is PII-scrubbed).
    prompt = f"""
    You are replying on WhatsApp on my behalf to {friend_name}.
    Match my natural texting style from our recent chat (casual, concise, Hinglish/English as appropriate).{facts_block}

    Friend's question: "{sanitize_for_llm(their_msg)}"
    My raw answer/instruction to you: "{sanitize_for_llm(owner_instruction)}"
    Recent chat history:
    {sanitize_for_llm(recent_history)}

    Write ONLY the final WhatsApp message to send to {friend_name}.
    """

    # Call Gemini and return just the clean reply text.
    return _get_client().models.generate_content(model=MODEL_ID, contents=prompt).text.strip()


def resolve_contact(contacts: list[tuple[str, str, str]], command: str) -> dict:
    """
    Figure out which saved contact you are talking about when you send a command
    in your Self-Chat (e.g. "Ask Rahul if he wants to play carrom").

    Returns a dictionary like:
      {"found": True, "chat_id": "rahul@lid", "name": "Rahul", "intent": "ask about carrom"}
    """
    # Scrub PII from each contact's stored facts before sharing the list with Gemini.
    sanitized_contacts = [
        (cid, name, sanitize_for_llm(facts)) for cid, name, facts in contacts
    ]

    # Ask Gemini to match the owner's command against the list of known contacts.
    resolve_prompt = f"""
    Known contacts (chat_id, name, facts): {sanitized_contacts}
    Owner command: "{sanitize_for_llm(command)}"

    Find which contact the owner is referring to.
    Return strict JSON:
    {{"found": true/false, "chat_id": "matching chat_id or empty", "name": "contact name", "intent": "what to ask or say"}}
    """

    # Ask Gemini to respond strictly in JSON format.
    raw = _get_client().models.generate_content(
        model=MODEL_ID,
        contents=resolve_prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    ).text
    return parse_json_response(raw)


def compose_outreach(
    name: str,
    command: str,
    recent_history: str,
    long_term_memories: str,
    contact_facts: str = "",
) -> str:
    """
    Draft a brand-new proactive WhatsApp message to a friend based on a command
    you typed in your Self-Chat, matching your usual tone and past context.
    """
    # Optional facts section (only added if we have stored facts for this friend).
    facts_block = (
        f"\n    Known facts about {name}: {sanitize_for_llm(contact_facts)}"
        if contact_facts
        else ""
    )

    compose_prompt = f"""
    Write a natural WhatsApp message from me to {name} based on my command.
    Use past chat context to add helpful, natural details (like usual timing, place, or inside context) if relevant.
    Match the tone of our previous messages.{facts_block}

    My command: "{sanitize_for_llm(command)}"
    Recent chat with {name}:
    {sanitize_for_llm(recent_history)}
    Relevant older memories:
    {sanitize_for_llm(long_term_memories)}

    Return ONLY the message text to send.
    """
    return _get_client().models.generate_content(model=MODEL_ID, contents=compose_prompt).text.strip()


def decide_reply(
    push_name: str,
    latest_msg: str,
    recent_history: str,
    long_term_memories: str,
    contact_facts: str = "",
) -> dict:
    """
    The core brain decision function for incoming friend messages.
    Asks Gemini two things:
      1. Are you confident enough to reply WITHOUT making new promises or guessing?
      2. If yes, what exact reply should be sent in my texting style?

    Returns: {"confident": bool, "reply": str}
    """
    # Optional facts section (only added if we have stored facts for this friend).
    facts_block = (
        f"\n    Known facts about {push_name}: {sanitize_for_llm(contact_facts)}"
        if contact_facts
        else ""
    )

    decision_prompt = f"""
    You are my personal WhatsApp assistant replying on my behalf to {push_name}.{facts_block}
    Recent conversation:
    {sanitize_for_llm(recent_history)}

    Relevant older memories with {push_name}:
    {sanitize_for_llm(long_term_memories)}

    Latest message from {push_name}: "{sanitize_for_llm(latest_msg)}"

    Rules:
    1. Set "confident": true ONLY if you already have the exact facts needed from chat history OR it is simple casual banter/greeting, AND it makes NO new commitment (no agreeing to meetups, times, money, favors, or promises you weren't explicitly told about).
    2. Set "confident": false if the message asks about availability, plans (like playing carrom), unknown facts, anything requiring my approval, or is spam/forwarded news/links that don't need a reply.
    3. Match my exact texting style from the recent conversation.

    Return strict JSON:
    {{
      "confident": true/false,
      "reply": "natural reply if confident is true, else empty string"
    }}
    """

    # Ask Gemini for strict JSON so we can reliably read `confident` and `reply`.
    raw_decision = _get_client().models.generate_content(
        model=MODEL_ID,
        contents=decision_prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    ).text
    return parse_json_response(raw_decision)


def extract_facts(
    push_name: str,
    recent_history: str,
    existing_facts: str = "",
) -> list[str]:
    """
    Read recent messages and pull out lasting, useful personal facts about a friend
    (like where they live, their job/college, hobbies, or regular plans).
    Ignores temporary chat like "eating lunch" or facts we already know.

    Returns a clean list of short strings (empty list if nothing new was learned).
    """
    # Don't waste an API call if there is no conversation text to analyze.
    if not recent_history.strip():
        return []

    prompt = f"""
    Extract ONLY durable, useful facts from this WhatsApp conversation with {push_name}
    (e.g., where someone lives, job/college, preferences, regular plans, relationship).
    Ignore temporary status ("eating lunch", "at PG right now"), greetings, or already-known facts.

    Already known facts: {sanitize_for_llm(existing_facts) or "None"}

    Conversation:
    {sanitize_for_llm(recent_history)}

    Return strict JSON:
    {{"facts": ["short fact 1", "short fact 2"]}}
    Return {{"facts": []}} if there are no new durable facts.
    """

    raw = _get_client().models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    ).text
    data = parse_json_response(raw)

    # Pull out the "facts" list and keep only non-empty text strings.
    facts = data.get("facts", [])
    return [f.strip() for f in facts if isinstance(f, str) and f.strip()]
