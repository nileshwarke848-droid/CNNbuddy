'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const { isPublicAddress, validatePublicHttpsUrl } = require('../browser-policy');

const publicLookup = async () => [{ address: '93.184.216.34', family: 4 }];

test('sandbox address policy allows public HTTPS and rejects unsafe schemes and local destinations', async () => {
  assert.equal(await validatePublicHttpsUrl('https://example.com/docs', { lookup: publicLookup }), 'https://example.com/docs');
  assert.equal(await validatePublicHttpsUrl('https://8.8.8.8/path'), 'https://8.8.8.8/path');
  for (const url of [
    'http://example.com',
    'file:///etc/passwd',
    'https://localhost/',
    'https://127.0.0.1/',
    'https://192.168.1.1/',
    'https://169.254.169.254/latest/',
    'https://service.local/',
    'https://service.internal/',
    'https://user:pass@example.com/',
    'https://example.com:0/',
  ]) {
    await assert.rejects(() => validatePublicHttpsUrl(url, { lookup: publicLookup }), undefined, url);
  }
});

test('DNS resolution fails closed if any address is local, private, or reserved', async () => {
  await assert.rejects(() => validatePublicHttpsUrl('https://mixed.example', {
    lookup: async () => [
      { address: '93.184.216.34', family: 4 },
      { address: '10.0.0.7', family: 4 },
    ],
  }), /public addresses/);
  await assert.rejects(() => validatePublicHttpsUrl('https://unknown.example', {
    lookup: async () => { throw new Error('NXDOMAIN'); },
  }), /could not be checked safely/);
  await assert.rejects(() => validatePublicHttpsUrl('https://no-address.example', {
    lookup: async () => [],
  }), /public addresses/);
});

test('public IP classification excludes private, link-local, loopback, multicast, and documentation ranges', () => {
  assert.equal(isPublicAddress('8.8.4.4'), true);
  assert.equal(isPublicAddress('2001:4860:4860::8888'), true);
  for (const address of [
    '0.0.0.0', '10.0.0.1', '100.64.0.2', '127.0.0.1', '169.254.10.20',
    '172.16.0.1', '192.168.0.1', '192.0.2.1', '198.18.0.1', '203.0.113.1', '224.0.0.1',
    '::', '::1', 'fc00::1', 'fe80::1', 'ff02::1', '2001::1', '2001:2::1',
    '2001:20::1', '2001:db8::1', '2002:0808:0808::1', '3fff::1',
  ]) assert.equal(isPublicAddress(address), false, address);
});
