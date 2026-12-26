# =============================================================================
# privacy.py — Privacy Protection, Redaction & Internal Auth Helpers
# =============================================================================
# Before sending any chat text to Google Gemini (an external cloud API), this
# file scrubs out sensitive personal info like phone numbers, OTPs, emails,
# API keys, and bank/card numbers.
# It also decides which messages should NEVER be saved to long-term memory
# embeddings, and verifies the secret password between the gateway and brain.
# =============================================================================

import hmac  # Used for safe password comparison that prevents timing attacks
import re    # Regular expressions for finding and replacing sensitive text patterns
from config import INTERNAL_API_SECRET, MY_SELF_CHAT

# -----------------------------------------------------------------------------
# List of (regex pattern, replacement text) rules for scrubbing private info.
# -----------------------------------------------------------------------------
# Order matters! More specific patterns (like API keys and emails) come FIRST
# so simpler patterns (like phone numbers) don't accidentally eat part of them.
_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Google API keys (start with "AIza" followed by 20+ letters/numbers)
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[API_KEY]"),

    # HTTP Bearer auth tokens (e.g. "Bearer eyJhbGci...")
    (re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), "Bearer [TOKEN]"),

    # Email addresses (e.g. "alice@gmail.com").
    # The negative lookahead `(?!...)` makes sure we do NOT redact WhatsApp IDs
    # that end in `@g.us` (group chats) or `@s.whatsapp.net` (phone JIDs).
    (
        re.compile(
            r"\b[A-Za-z0-9._%+\-]+@(?!g\.us\b|s\.whatsapp\.net\b)[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
        ),
        "[EMAIL]",
    ),

    # UPI payment IDs (e.g. "name@okicici", "9876543210@ybl").
    # Again, exclude WhatsApp internal IDs (`@lid`, `@s.whatsapp.net`, `@g.us`).
    (
        re.compile(
            r"\b[A-Za-z0-9.\-_]{2,}@(?!lid\b|s\.whatsapp\.net\b|g\.us\b)[A-Za-z]{2,20}\b"
        ),
        "[UPI_ID]",
    ),

    # URL query parameters (everything after `?` in a link, e.g. `?token=secret123`).
    # Keeps the base website URL intact so the AI still understands what link it is.
    (re.compile(r"(https?://[^\s?]+)\?[^\s]+", re.IGNORECASE), r"\1?[REDACTED]"),

    # Phone numbers (supports +91, 0-prefixed, and standard 10-digit Indian mobile numbers
    # with optional spaces or hyphens).
    (
        re.compile(
            r"(?<!\d)(?:\+?\d{1,3}[\s\-]?)?(?:\(?0?\d{3,5}\)?[\s\-]?)?[6-9]\d{4}[\s\-]?\d{5}(?!\d)"
        ),
        "[PHONE]",
    ),

    # 12-to-16 digit numbers (like credit/debit cards or Aadhaar IDs), with optional spaces/hyphens.
    (re.compile(r"\b\d(?:[ -]?\d){11,15}\b"), "[ID_OR_CARD]"),

    # Indian PAN card numbers (5 letters + 4 digits + 1 letter, e.g. ABCDE1234F).
    (re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"), "[PAN]"),

    # Indian bank IFSC codes (4 letters + "0" + 6 letters/digits, e.g. SBIN0001234).
    (re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"), "[IFSC]"),

    # OTP / PIN / CVV / verification codes (4 to 8 digits appearing right after words
    # like "otp", "pin", "code", "passcode", "cvv", or "verification").
    # Keeps the keyword (e.g. "OTP is ") so the sentence still makes sense, and hides only the digits.
    (
        re.compile(
            r"\b(otp|pin|code|passcode|cvv|verification)\b(\s*(?:is|:|-|=)?\s*)(\d{4,8})\b",
            re.IGNORECASE,
        ),
        r"\1\2[OTP]",
    ),
]


def sanitize_for_llm(text: str) -> str:
    """
    Replace sensitive personal details (emails, phone numbers, OTPs, keys, etc.)
    with safe placeholder tags like `[PHONE]` or `[OTP]`.

    We always run this BEFORE sending any message text to Gemini for replies
    or for generating memory embeddings.
    """
    # If the text is empty or None, return it immediately without doing any regex work.
    if not text:
        return text

    # Start with the original text and apply every redaction rule one after another.
    sanitized = text
    for pattern, replacement in _PII_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


# Markers indicating high-risk secrets that should NEVER even be indexed in long-term memory.
_SENSITIVE_MARKERS = (
    "[OTP]",
    "[ID_OR_CARD]",
    "[API_KEY]",
    "[PAN]",
    "[IFSC]",
    "Bearer [TOKEN]",
)


def should_embed(chat_id: str, text: str) -> bool:
    """
    Decide whether a message is safe to turn into a long-term memory embedding.

    Returns False if:
    1. It's from your own Self-Chat (commands shouldn't pollute friend memories).
    2. It contains high-risk secrets like OTPs, card numbers, PAN, IFSC, or API keys.
    """
    # Never create searchable embeddings for your private command Self-Chat.
    if chat_id == MY_SELF_CHAT:
        return False

    # Run the redactor and check if any high-risk secret marker showed up.
    sanitized = sanitize_for_llm(text)

    # Return True only if NONE of the sensitive markers were found.
    return not any(marker in sanitized for marker in _SENSITIVE_MARKERS)


def verify_internal_secret(provided_secret: str | None) -> bool:
    """
    Check whether an incoming webhook request carries the correct shared secret
    header (`X-Internal-Secret`).

    - Fails closed: if INTERNAL_API_SECRET is not configured at all, reject everything.
    - Uses `hmac.compare_digest` (constant-time comparison) so attackers cannot
      guess the secret character-by-character by measuring response times.
    """
    if not INTERNAL_API_SECRET or not provided_secret:
        return False
    return hmac.compare_digest(provided_secret, INTERNAL_API_SECRET)
