// =============================================================================
// gateway/test/index.test.js — Unit Tests for the Node.js Gateway Secret Check
// =============================================================================
// Verifies that `hasValidSecret` accepts the correct `X-Internal-Secret` header
// and rejects missing, wrong, or wrong-length secrets.
// =============================================================================

const test = require('node:test');            // Node's built-in test runner
const assert = require('node:assert/strict'); // Strict equality assertions

// Set a known secret BEFORE importing `index.js` so the module loads it.
process.env.INTERNAL_API_SECRET = 'unit-test-secret';
const { hasValidSecret } = require('../index.js');

/**
 * Helper to create a minimal fake Express request object with a `.get(header)` method.
 */
function makeReq(secretHeader) {
    return {
        get(name) {
            if (name.toLowerCase() === 'x-internal-secret') {
                return secretHeader;
            }
            return undefined;
        },
    };
}

test('hasValidSecret accepts matching X-Internal-Secret', () => {
    assert.equal(hasValidSecret(makeReq('unit-test-secret')), true);
});

test('hasValidSecret rejects missing or mismatched secrets', () => {
    assert.equal(hasValidSecret(makeReq('wrong-secret')), false); // Wrong value
    assert.equal(hasValidSecret(makeReq('short')), false);        // Different length
    assert.equal(hasValidSecret(makeReq(undefined)), false);      // Header missing completely
});
