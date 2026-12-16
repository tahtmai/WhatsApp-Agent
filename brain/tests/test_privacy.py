import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import privacy


class TestPrivacy(unittest.TestCase):
    def test_sanitize_redacts_pii(self):
        raw = (
            "Email me at alice@example.com, UPI bob@okicici, "
            "phone +91 9876543210, OTP is 482910, "
            "link https://example.com/auth?token=secret123"
        )
        cleaned = privacy.sanitize_for_llm(raw)
        self.assertIn("[EMAIL]", cleaned)
        self.assertIn("[UPI_ID]", cleaned)
        self.assertIn("[PHONE]", cleaned)
        self.assertIn("[OTP]", cleaned)
        self.assertIn("https://example.com/auth?[REDACTED]", cleaned)
        self.assertNotIn("alice@example.com", cleaned)
        self.assertNotIn("482910", cleaned)
        self.assertNotIn("secret123", cleaned)

    def test_sanitize_preserves_whatsapp_jids(self):
        msg = "Send to 1234567890@lid or group 99999@g.us"
        cleaned = privacy.sanitize_for_llm(msg)
        self.assertIn("1234567890@lid", cleaned)
        self.assertIn("99999@g.us", cleaned)

    def test_should_embed_skips_self_chat_and_secrets(self):
        self.assertFalse(privacy.should_embed(config.MY_SELF_CHAT, "hello world"))
        self.assertFalse(privacy.should_embed("friend@lid", "My OTP is 123456"))
        self.assertTrue(privacy.should_embed("friend@lid", "Let's meet at 5pm"))

    def test_verify_internal_secret(self):
        original = privacy.INTERNAL_API_SECRET
        try:
            privacy.INTERNAL_API_SECRET = ""
            self.assertFalse(privacy.verify_internal_secret(""))
            self.assertFalse(privacy.verify_internal_secret("anything"))

            privacy.INTERNAL_API_SECRET = "super-secret"
            self.assertTrue(privacy.verify_internal_secret("super-secret"))
            self.assertFalse(privacy.verify_internal_secret("wrong-secret"))
            self.assertFalse(privacy.verify_internal_secret(None))
        finally:
            privacy.INTERNAL_API_SECRET = original


if __name__ == "__main__":
    unittest.main()
