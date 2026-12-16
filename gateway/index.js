const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const { default: makeWASocket, useMultiFileAuthState, DisconnectReason } = require('@whiskeysockets/baileys');
const express = require('express');
const axios = require('axios');
const pino = require('pino');

const ROOT_ENV_PATH = path.resolve(__dirname, '../.env');
if (fs.existsSync(ROOT_ENV_PATH) && typeof process.loadEnvFile === 'function') {
    process.loadEnvFile(ROOT_ENV_PATH);
}

const app = express();
app.use(express.json());

const PHONE_NUMBER = process.env.WHATSAPP_PHONE_NUMBER; // 12-digit number (country code + number, no +)
const INTERNAL_API_SECRET = process.env.INTERNAL_API_SECRET || '';
const BRAIN_WEBHOOK_URL = process.env.BRAIN_WEBHOOK_URL || 'http://127.0.0.1:8000/webhook';
const GATEWAY_HOST = process.env.GATEWAY_HOST || '127.0.0.1';
let sock;
let pairingRequested = false;

function hasValidSecret(req) {
    const provided = req.get('x-internal-secret') || '';
    if (!INTERNAL_API_SECRET || provided.length !== INTERNAL_API_SECRET.length) {
        return false;
    }
    return crypto.timingSafeEqual(
        Buffer.from(provided, 'utf8'),
        Buffer.from(INTERNAL_API_SECRET, 'utf8')
    );
}

async function startWhatsApp() {
    const { state, saveCreds } = await useMultiFileAuthState('auth_info');

    sock = makeWASocket({
        auth: state,
        logger: pino({ level: 'silent' }),
        browser: ['Windows', 'Chrome', '120.0.0']
    });

    sock.ev.on('creds.update', saveCreds);

    sock.ev.on('connection.update', async (update) => {
        const { connection, lastDisconnect, qr } = update;

        // Request an 8-character pairing code instead of scanning a QR code
        if (qr && !pairingRequested && !sock.authState.creds.registered) {
            pairingRequested = true;
            if (!PHONE_NUMBER) {
                console.error('❌ WHATSAPP_PHONE_NUMBER is not set in .env. Add it (country code + number, no +) and restart.');
                return;
            }
            try {
                const code = await sock.requestPairingCode(PHONE_NUMBER);
                console.log(`\n🔑 Enter this Pairing Code on your phone: ${code}\n`);
            } catch (err) {
                console.error('Failed to get pairing code:', err.message);
            }
        }

        if (connection === 'close') {
            const shouldReconnect = lastDisconnect?.error?.output?.statusCode !== DisconnectReason.loggedOut;
            console.log('Connection closed. Reconnecting:', shouldReconnect);
            if (shouldReconnect) startWhatsApp();
        } else if (connection === 'open') {
            console.log('\n✅ Connected to WhatsApp! Waiting for messages...\n');
        }
    });

    sock.ev.on('messages.upsert', async ({ messages, type }) => {
        if (type !== 'notify') return;

        for (const msg of messages) {
            if (!msg.message) continue;
            const text = msg.message.conversation || msg.message.extendedTextMessage?.text;
            if (!text) continue;

            const rawSelfJid = sock.user?.lid || sock.user?.id || '';
            const selfChatId = rawSelfJid.replace(/:\d+@/, '@');

            const payload = {
                chat_id: msg.key.remoteJid,
                from_me: msg.key.fromMe,
                message_id: msg.key.id,
                push_name: msg.pushName || 'Unknown',
                text: text,
                self_chat_id: selfChatId
            };

            console.log('📩 Incoming:', payload);
            await axios.post(BRAIN_WEBHOOK_URL, payload, {
                headers: { 'X-Internal-Secret': INTERNAL_API_SECRET }
            }).catch((err) => {
                const status = err.response?.status ? `HTTP ${err.response.status}` : err.message;
                console.error('⚠️ Failed to forward message to brain:', status);
            });
        }
    });
}

app.post('/send', async (req, res) => {
    if (!hasValidSecret(req)) {
        return res.status(401).json({ status: 'error', error: 'Unauthorized' });
    }
    try {
        const { chat_id, text } = req.body;
        const sent = await sock.sendMessage(chat_id, { text });
        res.json({ status: 'sent', message_id: sent.key.id });
    } catch (err) {
        res.status(500).json({ status: 'error', error: err.message });
    }
});

if (require.main === module) {
    app.listen(3000, GATEWAY_HOST, () => {
        if (!INTERNAL_API_SECRET) {
            console.warn('⚠️ WARNING: INTERNAL_API_SECRET is not set. /send will reject all requests.');
        }
        console.log(`🚀 Gateway API listening on http://${GATEWAY_HOST}:3000`);
        startWhatsApp();
    });
}

module.exports = { app, hasValidSecret };