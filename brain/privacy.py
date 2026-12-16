"""Privacy and security helpers (PII scrubbing, embedding filters, auth)."""

import hmac
import re
from config import INTERNAL_API_SECRET, MY_SELF_CHAT

# Ordered from most specific to least specific to avoid partial overlaps.
_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # API keys / bearer tokens
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[API_KEY]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), "Bearer [TOKEN]"),
    # Email addresses (exclude WhatsApp JIDs @g.us, @s.whatsapp.net)
    (
        re.compile(
            r"\b[A-Za-z0-9._%+\-]+@(?!g\.us\b|s\.whatsapp\.net\b)[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
        ),
        "[EMAIL]",
    ),
    # UPI IDs (e.g. name@okicici, 9876543210@ybl) — exclude WhatsApp JIDs (@lid, @g.us)
    (
        re.compile(
            r"\b[A-Za-z0-9.\-_]{2,}@(?!lid\b|s\.whatsapp\.net\b|g\.us\b)[A-Za-z]{2,20}\b"
        ),
        "[UPI_ID]",
    ),
    # URL query parameters (may contain auth tokens or session IDs)
    (re.compile(r"(https?://[^\s?]+)\?[^\s]+", re.IGNORECASE), r"\1?[REDACTED]"),
    # Phone numbers (+91 / 0-prefixed / 10-digit Indian mobile numbers)
    (
        re.compile(
            r"(?<!\d)(?:\+?\d{1,3}[\s\-]?)?(?:\(?0?\d{3,5}\)?[\s\-]?)?[6-9]\d{4}[\s\-]?\d{5}(?!\d)"
        ),
        "[PHONE]",
    ),
    # 12-16 digit card / Aadhaar-style numbers (with optional spaces or hyphens)
    (re.compile(r"\b\d(?:[ -]?\d){11,15}\b"), "[ID_OR_CARD]"),
    # Indian PAN and IFSC codes
    (re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"), "[PAN]"),
    (re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"), "[IFSC]"),
    # Context-aware OTP / PIN / verification codes (4 to 8 digits near keywords)
    (
        re.compile(
            r"\b(otp|pin|code|passcode|cvv|verification)\b(\s*(?:is|:|-|=)?\s*)(\d{4,8})\b",
            re.IGNORECASE,
        ),
        r"\1\2[OTP]",
    ),
]


def sanitize_for_llm(text: str) -> str:
    """Redact sensitive PII before sending text to external LLM or embedding APIs."""
    if not text:
        return text
    sanitized = text
    for pattern, replacement in _PII_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


_SENSITIVE_MARKERS = (
    "[OTP]",
    "[ID_OR_CARD]",
    "[API_KEY]",
    "[PAN]",
    "[IFSC]",
    "Bearer [TOKEN]",
)


def should_embed(chat_id: str, text: str) -> bool:
    """Skip embeddings for Self-Chat and messages containing sensitive secrets/IDs."""
    if chat_id == MY_SELF_CHAT:
        return False
    sanitized = sanitize_for_llm(text)
    return not any(marker in sanitized for marker in _SENSITIVE_MARKERS)


def verify_internal_secret(provided_secret: str | None) -> bool:
    """Verify the shared secret header in constant time (fails closed if unset)."""
    if not INTERNAL_API_SECRET or not provided_secret:
        return False
    return hmac.compare_digest(provided_secret, INTERNAL_API_SECRET)
