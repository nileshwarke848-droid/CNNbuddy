'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const { findSensitiveContent } = require('../secret-scan');

test('local credential heuristics identify common secret-like patterns without returning values', () => {
  const samples = [
    ['-----BEGIN PRIVATE KEY-----', 'private-key-material'],
    ['AKIA1234567890ABCDEF', 'cloud-or-provider-token'],
    ['Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456', 'bearer-token'],
    ['api_key = "fake-example-token-value-12345"', 'credential-assignment'],
    ['eyJabcdefghijklmno.eyJabcdefghijklmno.abcdefghijklmnop', 'jwt-token'],
  ];
  for (const [content, expected] of samples) {
    const matches = findSensitiveContent(content);
    assert.ok(matches.some((match) => match.id === expected), `${expected} should be detected`);
    assert.equal(JSON.stringify(matches).includes(content), false);
  }
});

test('scanner remains a heuristic: ordinary text does not trigger and invalid input is ignored', () => {
  assert.deepEqual(findSensitiveContent('const color = "blue"; // nothing private here'), []);
  assert.deepEqual(findSensitiveContent(null), []);
  assert.deepEqual(findSensitiveContent(42), []);
});
