'use strict';

// Conservative local-only checks. These patterns never return matched values;
// they are a warning/blocking layer, not a guarantee that arbitrary secrets
// have been detected.
const RULES = [
  {
    id: 'private-key-material',
    label: 'private-key material',
    pattern: /-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----/i,
  },
  {
    id: 'cloud-or-provider-token',
    label: 'a cloud or provider token',
    pattern: /\b(?:AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{20,})\b/,
  },
  {
    id: 'bearer-token',
    label: 'a bearer token',
    pattern: /\bAuthorization\s*:\s*Bearer\s+[A-Za-z0-9._~+/-]{16,}={0,2}/i,
  },
  {
    id: 'credential-assignment',
    label: 'a likely credential assignment',
    pattern: /\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|passwd|secret)\b["']?\s*[:=]\s*["'][^"'\r\n]{8,}["']/i,
  },
  {
    id: 'jwt-token',
    label: 'a JWT-like token',
    pattern: /\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{8,}\b/,
  },
]

function findSensitiveContent(text) {
  if (typeof text !== 'string') return []
  return RULES.filter((rule) => rule.pattern.test(text)).map(({ id, label }) => ({ id, label }))
}

module.exports = { findSensitiveContent }
