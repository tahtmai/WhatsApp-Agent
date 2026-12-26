// =============================================================================
// gateway/index.js — Node.js WhatsApp Gateway (The Bridge)
// =============================================================================
// This service connects directly to WhatsApp using the Baileys library.
// It has two simple jobs:
//   1. Listen for incoming WhatsApp messages and forward them to the Python
//      "brain" server (`POST /webhook`).
//   2. Expose a local HTTP endpoint (`POST /send`) so the Python brain can ask
//      it to send WhatsApp messages on your behalf.
// =============================================================================

const crypto = require('crypto');  // Built-in Node module for safe secret comparison
const fs = require('fs');          // Built-in Node module to check if `.env` exists
const path = require('path');      // Built-in Node module for safe cross-platform file paths
const { default: makeWASocket, useMultiFileAuthState, DisconnectReason } = require('@whiskeysockets/baileys');
const express = require('express');  // Minimal web server for the `/send` API
const axios = require('axios');      // HTTP client used to forward messages to Python
const pino = require('pino');        // Logger required by Baileys (we silence its noisy logs)

// Load environment variables from the project root `.env` file (if it exists
// and this Node.js version supports `process.loadEnvFile`).
const ROOT_ENV_PATH = path.resolve(__dirname, '../.env');
if (fs.existsSync(ROOT_ENV_PATH) && typeof process.loadEnvFile === 'function') {
    process.loadEnvFile(ROOT_ENV_PATH);
}

// Create the Express web server and teach it to parse incoming JSON request bodies.
const app = express();
app.use(express.json());

// -----------------------------------------------------------------------------
// Configuration (read from `.env` or container environment variables)
// -----------------------------------------------------------------------------
// Your WhatsApp phone number in digits only (country code + number, no `+` sign),
// used to request an 8-character pairing code the first time you link your device.
const PHONE_NUMBER = process.env.WHATSAPP_PHONE_NUMBER;

// Shared secret password that MUST match `INTERNAL_API_SECRET` in `brain/.env`.
// Stops unauthorized local apps from sending WhatsApp messages via `/send`.
const INTERNAL_API_SECRET = process.env.INTERNAL_API_SECRET || '';

// Address of the Python brain webhook where incoming WhatsApp messages are forwarded.
const BRAIN_WEBHOOK_URL = process.env.BRAIN_WEBHOOK_URL || 'http://127.0.0.1:8000/webhook';

// Network host to bind this gateway on (defaults to localhost only for safety).
const GATEWAY_HOST = process.env.GATEWAY_HOST || '127.0.0.1';

// Holds the active WhatsApp socket connection once `startWhatsApp()` runs.
let sock;

// Tracks whether we already asked WhatsApp for a pairing code so we don't spam it.
let pairingRequested = false;

/**
 * Verify that an incoming HTTP request carries the exact `X-Internal-Secret` header.
 *
 * Uses `crypto.timingSafeEqual` (constant-time comparison) so attackers cannot
 * guess the secret by measuring tiny differences in response time.
 * Also fails closed (returns false) if INTERNAL_API_SECRET isn't set.
 */
function hasValidSecret(req) {
    // Read the header sent by the caller (case-insensitive via Express `req.get`).
    const provided = req.get('x-internal-secret') || '';

    // Reject immediately if no secret is configured or if the lengths don't match
    // (timingSafeEqual requires both buffers to have the exact same byte length).
    if (!INTERNAL_API_SECRET || provided.length !== INTERNAL_API_SECRET.length) {
        return false;
    }

    // Safely compare the two secrets byte-by-byte in constant time.
    return crypto.timingSafeEqual(
        Buffer.from(provided, 'utf8'),
        Buffer.from(INTERNAL_API_SECRET, 'utf8')
    );
}

/**
 * Connect to WhatsApp using Baileys, handle pairing/reconnection, and forward
 * every new incoming text message to the Python brain.
 */
async function startWhatsApp() {
    // Load (or create) saved login credentials inside the `gateway/auth_info/` folder
    // so you don't have to re-pair your phone every time you restart the gateway.
    const { state, saveCreds } = await useMultiFileAuthState('auth_info');

    // Open a WebSocket connection pretending to be WhatsApp Web on Chrome/Windows.
    sock = makeWASocket({
        auth: state,
        logger: pino({ level: 'silent' }),  // Hide verbose internal Baileys debug logs
        browser: ['Windows', 'Chrome', '120.0.0']
    });

    // Whenever WhatsApp updates encryption/login keys, save them to `auth_info/`.
    sock.ev.on('creds.update', saveCreds);

    // Watch connection state changes (connecting, QR/pairing needed, open, closed).
    sock.ev.on('connection.update', async (update) => {
        const { connection, lastDisconnect, qr } = update;

        // First-time login: request an 8-character pairing code instead of scanning a QR code.
        if (qr && !pairingRequested && !sock.authState.creds.registered) {
            pairingRequested = true;
            if (!PHONE_NUMBER) {
                console.error('❌ WHATSAPP_PHONE_NUMBER is not set in .env. Add it (country code + number, no +) and restart.');
                return;
            }
            try {
                // Ask WhatsApp for the code you type under "Linked Devices -> Link with phone number".
                const code = await sock.requestPairingCode(PHONE_NUMBER);
                console.log(`\n🔑 Enter this Pairing Code on your phone: ${code}\n`);
            } catch (err) {
                console.error('Failed to get pairing code:', err.message);
            }
        }

        // If the connection drops, reconnect automatically UNLESS you logged out from your phone.
        if (connection === 'close') {
            const shouldReconnect = lastDisconnect?.error?.output?.statusCode !== DisconnectReason.loggedOut;
            console.log('Connection closed. Reconnecting:', shouldReconnect);
            if (shouldReconnect) startWhatsApp();
        } else if (connection === 'open') {
            console.log('\n✅ Connected to WhatsApp! Waiting for messages...\n');
        }
    });

    // Listen for incoming (or newly sent) WhatsApp messages.
    sock.ev.on('messages.upsert', async ({ messages, type }) => {
        // Only handle real-time new messages (`notify`), ignoring old history sync batches.
        if (type !== 'notify') return;

        for (const msg of messages) {
            // Skip empty protocol/receipt events that have no actual message body.
            if (!msg.message) continue;

            // Plain texts live in `conversation`; replies/links/formatted texts live in `extendedTextMessage.text`.
            const text = msg.message.conversation || msg.message.extendedTextMessage?.text;

            // Skip non-text messages (stickers, images without captions, voice notes, etc.).
            if (!text) continue;

            // Determine our own WhatsApp Self-Chat ID (prefer `@lid` if present, else phone `@s.whatsapp.net`).
            const rawSelfJid = sock.user?.lid || sock.user?.id || '';
            // Strip any device suffix like `:12@lid` -> `@lid` so it matches normal chat IDs.
            const selfChatId = rawSelfJid.replace(/:\d+@/, '@');

            // Package the message into the exact JSON format expected by `brain/server.py` (`IncomingMsg`).
            const payload = {
                chat_id: msg.key.remoteJid,         // Conversation ID (friend's chat or Self-Chat)
                from_me: msg.key.fromMe,            // True if sent by your account
                message_id: msg.key.id,             // Unique WhatsApp message ID (used for echo prevention)
                push_name: msg.pushName || 'Unknown', // Sender's display name
                text: text,                         // The actual message text
                self_chat_id: selfChatId            // Your own Self-Chat ID
            };

            console.log('📩 Incoming:', payload);

            // Forward the message to the Python brain, proving our identity with the shared secret header.
            await axios.post(BRAIN_WEBHOOK_URL, payload, {
                headers: { 'X-Internal-Secret': INTERNAL_API_SECRET }
            }).catch((err) => {
                // Log the error neatly without crashing the gateway if the brain is down.
                const status = err.response?.status ? `HTTP ${err.response.status}` : err.message;
                console.error('⚠️ Failed to forward message to brain:', status);
            });
        }
    });
}

// -----------------------------------------------------------------------------
// HTTP Endpoint: POST /send
// -----------------------------------------------------------------------------
// Called by the Python brain when it wants to actually send a WhatsApp message.
app.post('/send', async (req, res) => {
    // Reject any request that doesn't have the correct `X-Internal-Secret` header.
    if (!hasValidSecret(req)) {
        return res.status(401).json({ status: 'error', error: 'Unauthorized' });
    }
    try {
        // Read the destination chat ID and message text from the JSON body.
        const { chat_id, text } = req.body;

        // Send the message through WhatsApp via the active Baileys socket.
        const sent = await sock.sendMessage(chat_id, { text });

        // Return the new message ID so the Python brain can ignore its own echo later.
        res.json({ status: 'sent', message_id: sent.key.id });
    } catch (err) {
        res.status(500).json({ status: 'error', error: err.message });
    }
});

// Only start the server and connect to WhatsApp when this file is run directly
// (`node index.js`). When imported by unit tests, skip starting the live server.
if (require.main === module) {
    app.listen(3000, GATEWAY_HOST, () => {
        if (!INTERNAL_API_SECRET) {
            console.warn('⚠️ WARNING: INTERNAL_API_SECRET is not set. /send will reject all requests.');
        }
        console.log(`🚀 Gateway API listening on http://${GATEWAY_HOST}:3000`);
        startWhatsApp();
    });
}

// Export `app` and `hasValidSecret` so automated tests can import and verify them.
module.exports = { app, hasValidSecret };
