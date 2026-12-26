# =============================================================================
# test_privacy.py — Unit Tests for PII Redaction, Memory Filters & Auth
# =============================================================================
# Checks that sensitive info is scrubbed before calling Gemini, WhatsApp IDs
# are kept intact, secrets aren't embedded, and secret header checks work safely.
# =============================================================================

import sys
import unittest
from pathlib import Path

# Add the `brain/` folder to Python's import path so we can import config & privacy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import privacy


class TestPrivacy(unittest.TestCase):
    def test_sanitize_redacts_pii(self):
        """Check that emails, UPI IDs, phone numbers, OTPs, and URL query tokens are hidden."""
        raw = (
            "Email me at alice@example.com, UPI bob@okicici, "
            "phone +91 9876543210, OTP is 482910, "
            "link https://example.com/auth?token=secret123"
        )
        cleaned = privacy.sanitize_for_llm(raw)

        # Confirm each sensitive item was replaced by its placeholder tag.
        self.assertIn("[EMAIL]", cleaned)
        self.assertIn("[UPI_ID]", cleaned)
        self.assertIn("[PHONE]", cleaned)
        self.assertIn("[OTP]", cleaned)
        self.assertIn("https://example.com/auth?[REDACTED]", cleaned)

        # Confirm the original private values are completely gone.
        self.assertNotIn("alice@example.com", cleaned)
        self.assertNotIn("482910", cleaned)
        self.assertNotIn("secret123", cleaned)

    def test_sanitize_preserves_whatsapp_jids(self):
        """Make sure WhatsApp IDs (@lid, @g.us) are NOT mistakenly redacted as emails/UPI IDs."""
        msg = "Send to 1234567890@lid or group 99999@g.us"
        cleaned = privacy.sanitize_for_llm(msg)
        self.assertIn("1234567890@lid", cleaned)
        self.assertIn("99999@g.us", cleaned)

    def test_should_embed_skips_self_chat_and_secrets(self):
        """Confirm Self-Chat commands and OTP messages are skipped from long-term embeddings."""
        self.assertFalse(privacy.should_embed(config.MY_SELF_CHAT, "hello world"))
        self.assertFalse(privacy.should_embed("friend@lid", "My OTP is 123456"))
        # Normal everyday messages SHOULD be allowed into long-term memory.
        self.assertTrue(privacy.should_embed("friend@lid", "Let's meet at 5pm"))

    def test_verify_internal_secret(self):
        """Verify secret checking fails closed when unset and rejects wrong/missing values."""
        original = privacy.INTERNAL_API_SECRET
        try:
            # When no secret is configured at all, reject everything.
            privacy.INTERNAL_API_SECRET = ""
            self.assertFalse(privacy.verify_internal_secret(""))
            self.assertFalse(privacy.verify_internal_secret("anything"))

            # When configured, accept only the exact matching secret.
            privacy.INTERNAL_API_SECRET = "super-secret"
            self.assertTrue(privacy.verify_internal_secret("super-secret"))
            self.assertFalse(privacy.verify_internal_secret("wrong-secret"))
            self.assertFalse(privacy.verify_internal_secret(None))
        finally:
            # Always restore the original secret so other tests aren't affected.
            privacy.INTERNAL_API_SECRET = original


if __name__ == "__main__":
    unittest.main()
