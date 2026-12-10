// ---------------------------------------------------------------------------
// CNNbuddy native web server — zero dependencies (node:http only).
//
//   node native/web/server.js [--port 8787] [--engine native/build/cnnbuddy-engine]
//
// Serves the single-page builder UI and proxies /api/engine to the C++ engine
// binary (stdin/stdout JSON, NDJSON when stream:true). The engine is spawned
// per request — same process model as the native window's in-process calls,
// but through the language boundary Node is best at: HTTP + child processes.
// ---------------------------------------------------------------------------
'use strict';

const http = require('http');
const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');

const ROOT = path.join(__dirname, '..', '..'); // repo root
const PUBLIC = path.join(__dirname, 'public');

function arg(name, dflt) {
  const i = process.argv.indexOf(name);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : dflt;
}
const PORT = parseInt(arg('--port', process.env.CNNBUDDY_PORT || '8787'), 10);
const ENGINE = path.resolve(ROOT, arg('--engine', 'native/build/cnnbuddy'));

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.json': 'application/json; charset=utf-8',
};

function sendJson(res, code, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(body);
}

// Run the engine with a JSON request; resolve with the parsed final result.
// For stream:true the NDJSON lines are written straight to `res` (chunked).
function runEngine(reqObj, res, stream) {
  if (!fs.existsSync(ENGINE)) {
    const err = {
      ok: false,
      reason:
        'engine binary missing — run ./install.sh (or: make -C native/core all)',
    };
    if (stream) {
      res.writeHead(500, { 'Content-Type': 'application/x-ndjson' });
      res.end(JSON.stringify(err) + '\n');
    } else sendJson(res, 500, err);
    return;
  }
  const child = spawn(ENGINE, [], {
    cwd: ROOT,
    env: { ...process.env, CNNBUDDY_DATA_DIR: path.join(ROOT, 'data') },
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  let stderr = '';
  child.stderr.on('data', (d) => (stderr += d));
  if (stream) {
    res.writeHead(200, {
      'Content-Type': 'application/x-ndjson; charset=utf-8',
      'Cache-Control': 'no-cache',
    });
    child.stdout.on('data', (d) => res.write(d)); // pass NDJSON through
    child.on('close', () => res.end());
    child.on('error', (e) => {
      res.write(JSON.stringify({ ok: false, reason: String(e) }) + '\n');
      res.end();
    });
  } else {
    let out = '';
    child.stdout.on('data', (d) => (out += d));
    child.on('close', () => {
      const line = out.trim().split('\n').filter(Boolean).pop();
      if (!line) {
        sendJson(res, 500, {
          ok: false,
          reason: 'engine produced no output' + (stderr ? ': ' + stderr.slice(0, 400) : ''),
        });
        return;
      }
      try {
        sendJson(res, 200, JSON.parse(line));
      } catch (e) {
        sendJson(res, 500, { ok: false, reason: 'bad engine JSON: ' + line.slice(0, 200) });
      }
    });
    child.on('error', (e) => sendJson(res, 500, { ok: false, reason: String(e) }));
  }
  child.stdin.on('error', () => {}); // engine may exit early
  child.stdin.end(JSON.stringify(reqObj));
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url, 'http://x');

  if (req.method === 'POST' && url.pathname === '/api/engine') {
    let body = '';
    req.on('data', (d) => (body += d));
    req.on('end', () => {
      let obj;
      try {
        obj = JSON.parse(body || '{}');
      } catch {
        return sendJson(res, 400, { ok: false, reason: 'bad request JSON' });
      }
      runEngine(obj, res, !!obj.stream);
    });
    return;
  }

  if (req.method === 'GET' && url.pathname === '/api/health') {
    return sendJson(res, 200, { ok: true, engine: fs.existsSync(ENGINE) });
  }

  // static files (no traversal)
  let rel = url.pathname === '/' ? '/index.html' : url.pathname;
  const file = path.normalize(path.join(PUBLIC, rel));
  if (!file.startsWith(PUBLIC)) {
    res.writeHead(403);
    return res.end('forbidden');
  }
  fs.readFile(file, (err, data) => {
    if (err) {
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      return res.end('not found');
    }
    res.writeHead(200, {
      'Content-Type': MIME[path.extname(file)] || 'application/octet-stream',
    });
    res.end(data);
  });
});

server.listen(PORT, '0.0.0.0', () => {
  const haveEngine = fs.existsSync(ENGINE);
  console.log(`CNNbuddy web UI   http://localhost:${PORT}`);
  console.log(`engine binary     ${ENGINE} ${haveEngine ? '[ok]' : '[MISSING - run ./install.sh]'}`);
});
