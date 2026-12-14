'use strict';

const dns = require('dns').promises;
const net = require('net');

const MAX_BROWSER_URL_CHARS = 2048;
const LOCAL_SUFFIXES = ['.localhost', '.local', '.internal', '.home', '.lan', '.test', '.invalid'];

function ipv4Bytes(address) {
  const parts = address.split('.');
  if (parts.length !== 4 || parts.some((part) => !/^\d{1,3}$/.test(part))) return null;
  const bytes = parts.map(Number);
  if (bytes.some((part) => part < 0 || part > 255)) return null;
  return bytes;
}

function isPublicIPv4(address) {
  const bytes = ipv4Bytes(address);
  if (!bytes) return false;
  const [a, b, c] = bytes;
  if (a === 0 || a === 10 || a === 127 || a >= 224) return false;
  if (a === 100 && b >= 64 && b <= 127) return false;
  if (a === 169 && b === 254) return false;
  if (a === 172 && b >= 16 && b <= 31) return false;
  if (a === 192 && (b === 168 || (b === 0 && c === 0) || (b === 0 && c === 2) || (b === 88 && c === 99) || (b === 51 && c === 100))) return false;
  if (a === 198 && ((b === 18 || b === 19) || (b === 51 && c === 100))) return false;
  if (a === 203 && b === 0 && c === 113) return false;
  return true;
}

function parseIPv6(address) {
  let raw = String(address).toLowerCase().replace(/^\[|\]$/g, '').split('%')[0];
  if (!raw || net.isIP(raw) !== 6) return null;
  let ipv4Tail = null;
  if (raw.includes('.')) {
    const lastColon = raw.lastIndexOf(':');
    ipv4Tail = ipv4Bytes(raw.slice(lastColon + 1));
    if (!ipv4Tail) return null;
    raw = `${raw.slice(0, lastColon)}:${((ipv4Tail[0] << 8) | ipv4Tail[1]).toString(16)}:${((ipv4Tail[2] << 8) | ipv4Tail[3]).toString(16)}`;
  }
  const halves = raw.split('::');
  if (halves.length > 2) return null;
  const left = halves[0] ? halves[0].split(':') : [];
  const right = halves.length === 2 && halves[1] ? halves[1].split(':') : [];
  const parsePart = (part) => part.map((word) => /^[0-9a-f]{1,4}$/.test(word) ? Number.parseInt(word, 16) : NaN);
  const leftWords = parsePart(left);
  const rightWords = parsePart(right);
  if ([...leftWords, ...rightWords].some((word) => !Number.isFinite(word))) return null;
  const fill = 8 - leftWords.length - rightWords.length;
  if (halves.length === 1 && fill !== 0) return null;
  if (halves.length === 2 && fill < 1) return null;
  const words = [...leftWords, ...Array(Math.max(0, fill)).fill(0), ...rightWords];
  if (words.length !== 8) return null;
  return { words, ipv4Tail };
}

function isPublicIPv6(address) {
  const parsed = parseIPv6(address);
  if (!parsed) return false;
  const words = parsed.words;
  // Only global-unicast 2000::/3 addresses are eligible. This excludes
  // loopback, unspecified, ULA, link-local, multicast, and IPv4-compatible.
  if ((words[0] & 0xe000) !== 0x2000) return false;
  // IETF protocol assignments (2001::/23), documentation, benchmarking,
  // and transition prefixes are not accepted as public web destinations.
  if (words[0] === 0x2001
      && (words[1] <= 0x01ff || words[1] === 0x0db8 || words[1] === 0x0002)) return false;
  if (words[0] === 0x2002) return false; // 6to4 may embed a private IPv4 destination.
  if (words[0] === 0x3fff && (words[1] & 0xf000) === 0) return false; // IPv6 documentation prefix 3fff::/20.
  // IPv4-mapped addresses are handled by the IPv4 policy, not accepted as v6.
  if (words.slice(0, 5).every((word) => word === 0) && words[5] === 0xffff) {
    return parsed.ipv4Tail ? isPublicIPv4(parsed.ipv4Tail.join('.')) : false;
  }
  return true;
}

function isPublicAddress(address) {
  const family = net.isIP(address);
  if (family === 4) return isPublicIPv4(address);
  if (family === 6) return isPublicIPv6(address);
  return false;
}

function isLocalHostname(host) {
  const normalized = String(host || '').toLowerCase().replace(/\.$/, '');
  return !normalized || normalized === 'localhost' || !normalized.includes('.')
    || LOCAL_SUFFIXES.some((suffix) => normalized.endsWith(suffix));
}

async function validatePublicHttpsUrl(raw, { lookup = dns.lookup } = {}) {
  if (typeof raw !== 'string' || !raw.trim() || raw.length > MAX_BROWSER_URL_CHARS
      || /[\u0000-\u0020\u007f]/.test(raw)) {
    throw new Error('Enter a valid HTTPS address up to 2,048 characters long.');
  }
  let url;
  try { url = new URL(raw); } catch {
    throw new Error('Enter a complete HTTPS address, such as https://example.com.');
  }
  const host = url.hostname.toLowerCase().replace(/^\[|\]$/g, '').replace(/\.$/, '');
  if (url.protocol !== 'https:' || !host || url.username || url.password || url.port === '0') {
    throw new Error('The sandbox browser accepts public HTTPS addresses only; file, local, and insecure HTTP addresses are blocked.');
  }
  if (isLocalHostname(host)) throw new Error('Local and private network websites are blocked in the sandbox browser.');
  if (net.isIP(host)) {
    if (!isPublicAddress(host)) throw new Error('Private, reserved, and loopback IP addresses are blocked in the sandbox browser.');
    return url.href;
  }
  let resolved;
  try { resolved = await lookup(host, { all: true, verbatim: true }); } catch {
    throw new Error('That website could not be checked safely. Confirm it has a public DNS address and try again.');
  }
  const addresses = Array.isArray(resolved) ? resolved.map((item) => item?.address).filter(Boolean) : [resolved?.address].filter(Boolean);
  if (!addresses.length || addresses.some((address) => !isPublicAddress(address))) {
    throw new Error('That website does not resolve only to public addresses; local, private, and reserved network destinations are blocked.');
  }
  return url.href;
}

module.exports = {
  MAX_BROWSER_URL_CHARS,
  isLocalHostname,
  isPublicAddress,
  isPublicIPv4,
  isPublicIPv6,
  validatePublicHttpsUrl,
};
