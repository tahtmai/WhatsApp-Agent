const test = require('node:test');
const assert = require('node:assert/strict');

process.env.INTERNAL_API_SECRET = 'unit-test-secret';
const { hasValidSecret } = require('../index.js');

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
    assert.equal(hasValidSecret(makeReq('wrong-secret')), false);
    assert.equal(hasValidSecret(makeReq('short')), false);
    assert.equal(hasValidSecret(makeReq(undefined)), false);
});
