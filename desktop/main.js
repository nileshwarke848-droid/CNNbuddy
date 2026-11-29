// CNNbuddy Desktop — a separate app window for the local CNNbuddy install.
// It is intentionally a thin shell: it does NOT bundle Python or PyTorch.
// Run install.bat (or install.sh on macOS/Linux) first; this window starts
// that exact same backend and opens it without a browser chrome.
'use strict';

const { app, BrowserWindow, shell, Tray, Menu, nativeImage } = require('electron');
const path = require('path');
const fs = require('fs');
const http = require('http');
const { spawn, exec } = require('child_process');

const ROOT = path.resolve(__dirname, '..');
const PORT = process.env.CNNbuddy_PORT || '8000';
const APP_URL = `http://127.0.0.1:${PORT}`;
const HEALTH_URL = `${APP_URL}/api/health`;
const READY_TIMEOUT_MS = 60000;

let backendProcess = null;
let win = null;
let tray = null;
let isQuitting = false;

function repoPath(...parts) {
  return path.join(ROOT, ...parts);
}

function venvPython() {
  if (process.platform === 'win32') {
    return repoPath('backend', '.venv', 'Scripts', 'python.exe');
  }
  return repoPath('backend', '.venv', 'bin', 'python');
}

function isInstalled() {
  return fs.existsSync(venvPython()) && fs.existsSync(repoPath('frontend', 'dist', 'index.html'));
}

function requestOk(url, timeoutMs = 1500) {
  return new Promise((resolve) => {
    const req = http.get(url, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.setTimeout(timeoutMs, () => {
      req.destroy();
      resolve(false);
    });
    req.on('error', () => resolve(false));
  });
}

function waitForBackend(deadline) {
  return new Promise((resolve) => {
    const tick = async () => {
      if (await requestOk(HEALTH_URL)) return resolve(true);
      if (Date.now() > deadline) return resolve(false);
      setTimeout(tick, 400);
    };
    tick();
  });
}

function logPath() {
  const dir = path.join(app.getPath('userData'), 'logs');
  fs.mkdirSync(dir, { recursive: true });
  return path.join(dir, 'backend.log');
}

const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function startBackend() {
  let log = null;
  let stdio = 'ignore';
  let fdToClose;
  try {
    log = logPath();
    const out = fs.openSync(log, 'a');
    stdio = ['ignore', out, out];
    // fd is handed to the child; close our copy once spawn() has dup'd it
    fdToClose = out;
  } catch (err) {
    console.error(`could not open backend log file (${err}); starting without one`);
  }
  const child = spawn(venvPython(), [repoPath('backend', 'main.py')], {
    cwd: ROOT,
    env: { ...process.env, CNNbuddy_PORT: PORT },
    windowsHide: true,
    stdio,
  });
  if (fdToClose !== undefined) fs.closeSync(fdToClose);
  backendProcess = child;
  child.on('error', (err) => {
    console.error(`failed to start backend: ${err.message}`);
    backendProcess = null;
  });
  child.on('exit', (code) => {
    if (code && code !== 0) {
      console.error(`backend exited with code ${code}; log: ${log ?? 'unavailable'}`);
    }
  });
  return log;
}

function showAndFocusWindow() {
  if (!win) return;
  if (win.isMinimized()) win.restore();
  win.show();
  win.focus();
}

function loginItemEnabled() {
  try { return app.getLoginItemSettings().openAtLogin === true; } catch { return false; }
}

function setLoginItem(enabled) {
  try { app.setLoginItemSettings({ openAtLogin: enabled }); } catch (err) {
    console.error(`could not toggle start-with-Windows: ${err}`);
  }
}

function setupTray() {
  if (tray) return;
  try {
    const icon = nativeImage.createFromPath(repoPath('assets', 'AppIcon-1024.png')).resize({ width: 16, height: 16 });
    tray = new Tray(icon);
    tray.setToolTip('CNNbuddy — local server running');
    const menu = Menu.buildFromTemplate([
      { label: 'Open CNNbuddy', click: showAndFocusWindow },
      {
        label: 'Start with Windows',
        type: 'checkbox',
        checked: loginItemEnabled(),
        click: (item) => setLoginItem(!!item.checked),
      },
      { type: 'separator' },
      { label: 'Quit CNNbuddy', click: () => { isQuitting = true; app.quit(); } },
    ]);
    tray.setContextMenu(menu);
    tray.on('click', showAndFocusWindow);
  } catch (err) {
    console.error(`tray unavailable (${err}) — closing the window will quit instead`);
    tray = null;
  }
}

function killBackendTree() {
  if (!backendProcess || backendProcess.killed) return;
  const pid = backendProcess.pid;
  if (process.platform === 'win32') {
    exec(`taskkill /PID ${pid} /T /F`, () => {});
  } else {
    backendProcess.kill('SIGTERM');
  }
  backendProcess = null;
}

function showErrorPage(title, detail) {
  if (!win) return;
  const safeTitle = escapeHtml(title);
  const safeDetail = escapeHtml(detail);
  const html = `<!doctype html><html><head><title>${safeTitle}</title>
<style>body{font-family:system-ui;max-width:640px;margin:80px auto;line-height:1.5;color:#2b2620}code,pre{background:#eee5d8;padding:2px 6px;border-radius:6px}pre{padding:12px;white-space:pre-wrap}</style>
</head><body><h1>${safeTitle}</h1><pre>${safeDetail}</pre></body></html>`;
  win.loadURL('data:text/html;charset=utf-8,' + encodeURIComponent(html));
}

async function createMainWindow() {
  win = new BrowserWindow({
    width: 1500,
    height: 950,
    minWidth: 1100,
    minHeight: 700,
    backgroundColor: '#f5efe4',
    title: 'CNNbuddy',
    icon: repoPath('assets', 'AppIcon-1024.png'),
    autoHideMenuBar: true,
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  // Open target=_blank / external links in the system browser, never in-app.
  win.on('close', (event) => {
    if (isQuitting || !tray) return; // no tray → closing quits normally
    event.preventDefault();
    win.hide();
    try { tray.displayBalloon({ title: 'CNNbuddy', content: 'Still running in the system tray — right-click the icon and choose Quit to stop it.' }); } catch {}
  });

  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url)) shell.openExternal(url);
    return { action: 'deny' };
  });
  win.webContents.on('will-navigate', (event, url) => {
    if (url !== APP_URL && !url.startsWith(APP_URL + '/')) event.preventDefault();
  });

  setupTray();

  if (!isInstalled()) {
    showErrorPage('CNNbuddy is not installed yet',
      'Run install.bat first, then start CNNbuddy again.\n\n' +
      'Expected: backend\\.venv (Python env with PyTorch) and frontend\\dist (built web app).');
    return;
  }

  const alreadyRunning = await requestOk(HEALTH_URL);
  let backendLog = null;
  if (!alreadyRunning) backendLog = startBackend();

  const up = await waitForBackend(Date.now() + READY_TIMEOUT_MS);
  if (!up) {
    showErrorPage('CNNbuddy backend did not start',
      (backendLog ? 'Log: ' + backendLog + '\n\n' : 'Port 8000 answered slowly.\n\n') +
      'Common causes: another app is using port 8000, install.bat did not finish, or the PyTorch install is broken.\n' +
      'Fix: close anything on port 8000, re-run install.bat, then try again.');
    return;
  }

  await win.loadURL(APP_URL);
}

const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (win) {
      if (win.isMinimized()) win.restore();
      win.focus();
    }
  });

  app.whenReady().then(createMainWindow);
  app.on('window-all-closed', () => app.quit());
  app.on('before-quit', () => { isQuitting = true; if (tray) { tray.destroy(); tray = null; } killBackendTree(); });
  app.on('quit', killBackendTree);
}
