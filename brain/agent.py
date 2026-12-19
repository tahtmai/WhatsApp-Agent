import json
from google import genai
from google.genai import types
from config import GEMINI_API_KEY, MODEL_ID
from privacy import sanitize_for_llm

# Reads GEMINI_API_KEY from config (terminal environment / .env)
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def _get_client() -> genai.Client:
    """Return an initialized Gemini client or raise a clear error if the API key is missing."""
    if client is None:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to .env or your environment variables."
        )
    return client


def parse_json_response(raw_text: str) -> dict:
    """Strip optional markdown code fences and parse JSON from a model response."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(cleaned)


def compose_escalated_reply(
    friend_name: str,
    their_msg: str,
    owner_instruction: str,
    recent_history: str,
    contact_facts: str = "",
) -> str:
    """Generate a natural reply to a friend using the owner's clarifying answer."""
    facts_block = (
        f"\n    Known facts about {friend_name}: {sanitize_for_llm(contact_facts)}"
        if contact_facts
        else ""
    )
    prompt = f"""
    You are replying on WhatsApp on my behalf to {friend_name}.
    Match my natural texting style from our recent chat (casual, concise, Hinglish/English as appropriate).{facts_block}

    Friend's question: "{sanitize_for_llm(their_msg)}"
    My raw answer/instruction to you: "{sanitize_for_llm(owner_instruction)}"
    Recent chat history:
    {sanitize_for_llm(recent_history)}

    Write ONLY the final WhatsApp message to send to {friend_name}.
    """
    return _get_client().models.generate_content(model=MODEL_ID, contents=prompt).text.strip()


def resolve_contact(contacts: list[tuple[str, str, str]], command: str) -> dict:
    """Identify which saved contact an owner command refers to."""
    sanitized_contacts = [
        (cid, name, sanitize_for_llm(facts)) for cid, name, facts in contacts
    ]
    resolve_prompt = f"""
    Known contacts (chat_id, name, facts): {sanitized_contacts}
    Owner command: "{sanitize_for_llm(command)}"

    Find which contact the owner is referring to.
    Return strict JSON:
    {{"found": true/false, "chat_id": "matching chat_id or empty", "name": "contact name", "intent": "what to ask or say"}}
    """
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
    """Draft a proactive WhatsApp message to a contact based on an owner command."""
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
    """Decide whether to auto-reply to a friend or ignore when not confident."""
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
    """Extract durable personal facts from recent chat history for long-term contact memory."""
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
    facts = data.get("facts", [])
    return [f.strip() for f in facts if isinstance(f, str) and f.strip()]
