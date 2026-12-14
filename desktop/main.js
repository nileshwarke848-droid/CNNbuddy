// CNNbuddy Desktop — a separate app window for the local CNNbuddy install.
// It is intentionally a thin shell: it does NOT bundle Python or PyTorch.
// Run install.bat (or install.sh on macOS/Linux) first; this window starts
// that exact same backend and opens it without a browser chrome.
'use strict';

const { app, BrowserWindow, shell, Tray, Menu, nativeImage, screen, dialog, ipcMain, safeStorage, session } = require('electron');
const path = require('path');
const fs = require('fs');
const http = require('http');
const { spawn, exec } = require('child_process');
const { LocalWorkspace } = require('./workspace');
const { CommandRunner, assertNotElevated, prepareCommand, verifyPreparedExecutable } = require('./command-runner');
const { SandboxBrowser } = require('./sandbox-browser');

const ROOT = path.resolve(__dirname, '..');
const PORT = process.env.CNNbuddy_PORT || '8000';
const APP_URL = `http://127.0.0.1:${PORT}`;
const HEALTH_URL = `${APP_URL}/api/health`;
const READY_TIMEOUT_MS = 60000;

// Keep logs, browser data, and the bundled backend's writable files together
// under %APPDATA%\\CNNbuddy rather than using the developer package name.
app.setName('CNNbuddy');

let backendProcess = null;
let win = null;
let tray = null;
let isQuitting = false;
let keepRunningInTray = false;
let workspaceService = null;
const commandRunner = new CommandRunner();
const sandboxBrowser = new SandboxBrowser({ BrowserWindow, session, dialog });

function repoPath(...parts) {
  return path.join(ROOT, ...parts);
}

function venvPython() {
  if (process.platform === 'win32') {
    return repoPath('backend', '.venv', 'Scripts', 'python.exe');
  }
  return repoPath('backend', '.venv', 'bin', 'python');
}

function packagedBackend() {
  return path.join(process.resourcesPath, 'runtime', 'backend', 'CNNbuddyBackend', 'CNNbuddyBackend.exe');
}

function appIconPath() {
  return app.isPackaged
    ? path.join(process.resourcesPath, 'assets', 'AppIcon-1024.png')
    : repoPath('assets', 'AppIcon-1024.png');
}

function isInstalled() {
  if (app.isPackaged) {
    return fs.existsSync(packagedBackend()) &&
      fs.existsSync(path.join(process.resourcesPath, 'shared', 'dataset_meta.json')) &&
      fs.existsSync(appIconPath());
  }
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
  const packaged = app.isPackaged;
  const dataRoot = path.join(app.getPath('userData'), 'data');
  const command = packaged ? packagedBackend() : venvPython();
  const args = packaged ? [] : [repoPath('backend', 'main.py')];
  const env = { ...process.env, CNNbuddy_PORT: PORT };
  if (packaged) {
    fs.mkdirSync(dataRoot, { recursive: true });
    env.CNNBUDDY_DATA_DIR = dataRoot;
    env.CNNBUDDY_SHARED_DIR = path.join(process.resourcesPath, 'shared');
    env.CNNBUDDY_HOST = (env.CNNBUDDY_LAN_GROUPS === '1' || env.CNNBUDDY_LAN_TRAINING === '1') ? '0.0.0.0' : '127.0.0.1';
  }
  const child = spawn(command, args, {
    cwd: packaged ? dataRoot : ROOT,
    env,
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

function assertWorkspaceBackupEncryptionAvailable() {
  if (!safeStorage || !safeStorage.isEncryptionAvailable()) {
    throw new Error('Secure OS-backed storage is unavailable. CNNbuddy will not create unencrypted undo backups.');
  }
  if (process.platform === 'linux') {
    const backend = typeof safeStorage.getSelectedStorageBackend === 'function'
      ? safeStorage.getSelectedStorageBackend()
      : '';
    if (!['gnome_libsecret', 'kwallet', 'kwallet5', 'kwallet6'].includes(backend)) {
      throw new Error('A secure Linux keyring is unavailable. CNNbuddy will not create unencrypted undo backups.');
    }
  }
}

function getWorkspaceService() {
  if (!workspaceService) {
    assertWorkspaceBackupEncryptionAvailable();
    workspaceService = new LocalWorkspace({
      backupRoot: path.join(app.getPath('userData'), 'workspace-backups'),
      encryptBackup: (text) => safeStorage.encryptString(text),
      decryptBackup: (bytes) => safeStorage.decryptString(bytes),
    });
  }
  return workspaceService;
}

function requireTrustedWorkspaceFrame(event) {
  if (!win || win.isDestroyed() || event.sender !== win.webContents) {
    throw new Error('The local workspace is available only in the CNNbuddy desktop window.');
  }
  const frame = event.senderFrame;
  if (frame && frame.parent) throw new Error('The local workspace is not available to embedded pages.');
  let origin = '';
  try { origin = new URL(frame?.url || event.sender.getURL()).origin; } catch {}
  if (origin !== new URL(APP_URL).origin) {
    throw new Error('The local workspace is available only to the trusted CNNbuddy screen.');
  }
}

function registerWorkspaceIpc() {
  ipcMain.handle('workspace:choose-folder', async (event) => {
    requireTrustedWorkspaceFrame(event);
    const service = getWorkspaceService();
    const result = await dialog.showOpenDialog(win, {
      title: 'Choose one project folder for CNNbuddy',
      properties: ['openDirectory'],
    });
    if (result.canceled || result.filePaths.length !== 1) return null;
    return service.chooseFolder(result.filePaths[0]);
  });

  ipcMain.handle('workspace:close-folder', (event) => {
    requireTrustedWorkspaceFrame(event);
    return getWorkspaceService().closeFolder();
  });

  ipcMain.handle('workspace:list-files', (event) => {
    requireTrustedWorkspaceFrame(event);
    return getWorkspaceService().listFiles();
  });

  ipcMain.handle('workspace:list-undo-history', (event) => {
    requireTrustedWorkspaceFrame(event);
    return getWorkspaceService().listUndoHistory();
  });

  ipcMain.handle('workspace:read-file', (event, relativePath) => {
    requireTrustedWorkspaceFrame(event);
    return getWorkspaceService().readFile(relativePath);
  });

  ipcMain.handle('workspace:apply-file-change', async (event, proposal) => {
    requireTrustedWorkspaceFrame(event);
    return getWorkspaceService().applyFileChange(proposal, async (details) => {
      if (!win || win.isDestroyed()) return false;
      const answer = await dialog.showMessageBox(win, {
        type: 'warning',
        title: 'Approve this file change?',
        message: `Apply the reviewed change to “${details.path}”?`,
        detail: `Project folder: ${details.folderName}\nCNNbuddy will save the original in local app data and write only this file under the selected folder. The backup is encrypted with this computer's secure OS storage. No terminal command will run. Review the diff in CNNbuddy before approving.`,
        buttons: ['Apply reviewed change', 'Cancel'],
        defaultId: 1,
        cancelId: 1,
        noLink: true,
      });
      return answer.response === 0;
    });
  });

  ipcMain.handle('workspace:undo-file-change', async (event, undoId) => {
    requireTrustedWorkspaceFrame(event);
    return getWorkspaceService().undoFileChange(undoId, async (details) => {
      if (!win || win.isDestroyed()) return false;
      const answer = await dialog.showMessageBox(win, {
        type: 'warning',
        title: 'Approve undo?',
        message: `Restore the original version of “${details.path}”?`,
        detail: `Project folder: ${details.folderName}\nThe local app-data backup is encrypted with this computer's secure OS storage. CNNbuddy will restore it only if the file still matches the version created by the approved change.`,
        buttons: ['Restore original', 'Cancel'],
        defaultId: 1,
        cancelId: 1,
        noLink: true,
      });
      return answer.response === 0;
    });
  });

  ipcMain.handle('workspace:run-command', async (event, request) => {
    requireTrustedWorkspaceFrame(event);
    if (!win || win.isDestroyed()) throw new Error('The CNNbuddy window is not available.');
    const workspace = getWorkspaceService();
    const prepared = await prepareCommand(request, workspace);
    assertNotElevated();
    const detail = [
      `Executable: ${prepared.executable}`,
      `Arguments (separate argv values; no shell string): ${JSON.stringify(prepared.args)}`,
      `Working folder: ${prepared.workingDirectoryAbsolute}`,
      `Executable SHA-256: ${prepared.sha256}`,
      '',
      'This runs as the current CNNbuddy user, without CNNbuddy requesting administrator elevation. It may read or change files outside the selected project folder, use the network, and start other programs. Review every argument. If the command or a program it starts asks for elevated access, cancel that separate system prompt.',
      '',
      'Standard input is closed. Output is capped at 256 KB and the process is stopped after 2 minutes. Cancel stops the process tree where the OS permits.',
    ].join('\n');
    const answer = await dialog.showMessageBox(win, {
      type: 'warning',
      title: 'Run this exact command?',
      message: 'Approve one command for this project session',
      detail,
      buttons: ['Run this exact command', 'Cancel'],
      defaultId: 1,
      cancelId: 1,
      noLink: true,
    });
    if (answer.response !== 0) return { cancelled: true };
    requireTrustedWorkspaceFrame(event);
    const currentDirectory = workspace.resolveDirectory(prepared.workingDirectory);
    if (currentDirectory.absolutePath !== prepared.workingDirectoryAbsolute) {
      throw new Error('The command working folder changed while awaiting approval; nothing was run.');
    }
    assertNotElevated();
    await verifyPreparedExecutable(prepared);
    // Executable hashing is asynchronous. Recheck after that await so a page
    // reload/navigation cannot revoke the view while this IPC request is paused.
    requireTrustedWorkspaceFrame(event);
    return commandRunner.run(prepared);
  });

  ipcMain.handle('workspace:cancel-command', (event) => {
    requireTrustedWorkspaceFrame(event);
    return { cancelled: commandRunner.cancel() };
  });
}

function registerSandboxBrowserIpc() {
  ipcMain.handle('browser:open', (event, url) => {
    requireTrustedWorkspaceFrame(event);
    return sandboxBrowser.open(url, win);
  });
  ipcMain.handle('browser:close', (event) => {
    requireTrustedWorkspaceFrame(event);
    return sandboxBrowser.close();
  });
  ipcMain.handle('browser:status', (event) => {
    requireTrustedWorkspaceFrame(event);
    return sandboxBrowser.status();
  });
  ipcMain.handle('browser:navigate', (event, url) => {
    requireTrustedWorkspaceFrame(event);
    return sandboxBrowser.navigate(url, win);
  });
  ipcMain.handle('browser:back', (event) => {
    requireTrustedWorkspaceFrame(event);
    return sandboxBrowser.goBack();
  });
  ipcMain.handle('browser:forward', (event) => {
    requireTrustedWorkspaceFrame(event);
    return sandboxBrowser.goForward();
  });
  ipcMain.handle('browser:inspect', (event) => {
    requireTrustedWorkspaceFrame(event);
    return sandboxBrowser.inspect();
  });
  ipcMain.handle('browser:inspect-for-agent', (event, provider) => {
    requireTrustedWorkspaceFrame(event);
    return sandboxBrowser.inspectForAgent(provider);
  });
  ipcMain.handle('browser:controls-for-agent', (event, provider) => {
    requireTrustedWorkspaceFrame(event);
    return sandboxBrowser.controlsForAgent(provider);
  });
  ipcMain.handle('browser:click', (event, index) => {
    requireTrustedWorkspaceFrame(event);
    return sandboxBrowser.click(index);
  });
  ipcMain.handle('browser:fill', (event, index, value) => {
    requireTrustedWorkspaceFrame(event);
    return sandboxBrowser.fill(index, value);
  });
  ipcMain.handle('browser:submit', (event, formIndex) => {
    requireTrustedWorkspaceFrame(event);
    return sandboxBrowser.submit(formIndex);
  });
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

function traySettingsPath() {
  return path.join(app.getPath('userData'), 'desktop-settings.json');
}

function loadTraySetting() {
  try {
    const settings = JSON.parse(fs.readFileSync(traySettingsPath(), 'utf8'));
    keepRunningInTray = settings.keepRunningInTray === true;
  } catch { keepRunningInTray = false; }
}

function setKeepRunningInTray(enabled) {
  keepRunningInTray = !!enabled;
  try {
    const settingsPath = traySettingsPath();
    fs.mkdirSync(path.dirname(settingsPath), { recursive: true });
    fs.writeFileSync(settingsPath, JSON.stringify({ keepRunningInTray }, null, 2), { mode: 0o600 });
  } catch (err) { console.error(`could not save background setting: ${err}`); }
}

function setupTray() {
  if (tray) return;
  try {
    const icon = nativeImage.createFromPath(appIconPath()).resize({ width: 16, height: 16 });
    tray = new Tray(icon);
    tray.setToolTip('CNNbuddy — local server running');
    const menu = Menu.buildFromTemplate([
      { label: 'Open CNNbuddy', click: showAndFocusWindow },
      {
        label: 'Keep running in tray after closing the window',
        type: 'checkbox',
        checked: keepRunningInTray,
        click: (item) => setKeepRunningInTray(!!item.checked),
      },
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
  const recoveryHint = app.isPackaged
    ? 'If this keeps happening, run the CNNbuddy Setup installer again and choose Repair or Install. Your projects and training files are kept in your Windows user folder.'
    : 'If setup is incomplete, close this window, run install.bat from your CNNbuddy folder, and open CNNbuddy again.';
  const safeRecoveryHint = escapeHtml(recoveryHint);
  const html = `<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${safeTitle} · CNNbuddy</title>
<style>
*{box-sizing:border-box}body{margin:0;min-height:100vh;padding:32px 18px;display:grid;place-items:center;background:#faf7ef;color:#262119;font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
.card{width:min(100%,680px);padding:clamp(24px,5vw,44px);border:1px solid #e5dece;border-radius:24px;background:#fffdf8;box-shadow:0 22px 54px rgba(38,33,25,.1)}
.brand{display:flex;align-items:center;gap:12px;margin-bottom:30px}.logo{display:grid;place-items:center;width:44px;height:44px;border-radius:14px;background:#29251e;color:white;font-size:23px}.brand strong{display:block;font:600 19px Georgia,serif}.brand small{color:#8f887c;font-size:12px}
.kicker{color:#a94f24;font-size:11px;font-weight:750;letter-spacing:.13em;text-transform:uppercase}h1{margin:8px 0 12px;font:600 clamp(28px,5vw,40px)/1.15 Georgia,serif;letter-spacing:-.03em}p{color:#585249}.detail{margin:20px 0;padding:16px;border:1px solid #ece6d9;border-radius:12px;background:#f7f3eb;color:#474136;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.65 ui-monospace,Consolas,monospace}.hint{padding:14px 16px;border-left:3px solid #c4632e;border-radius:0 10px 10px 0;background:#f6e7d9;color:#60402b;font-size:13px}.foot{margin-top:22px;color:#8f887c;font-size:12px}
</style></head><body><main class="card"><div class="brand"><span class="logo">🧠</span><span><strong>CNNbuddy</strong><small>Your local AI workshop</small></span></div><span class="kicker">A quick fix may help</span><h1>${safeTitle}</h1><p>CNNbuddy could not open its workspace yet. Your saved project files have not been removed.</p><div class="detail">${safeDetail}</div><div class="hint">${safeRecoveryHint} If it still does not start, share the exact message above when asking for help.</div><div class="foot">CNNbuddy runs on this computer. This screen does not send your project data anywhere.</div></main></body></html>`;
  win.loadURL('data:text/html;charset=utf-8,' + encodeURIComponent(html));
}

async function createMainWindow() {
  loadTraySetting();
  const { width: availableWidth, height: availableHeight } = screen.getPrimaryDisplay().workAreaSize;
  const windowWidth = Math.max(760, Math.min(1500, availableWidth - 32));
  const windowHeight = Math.max(600, Math.min(950, availableHeight - 32));
  win = new BrowserWindow({
    width: windowWidth,
    height: windowHeight,
    minWidth: Math.min(1100, windowWidth),
    minHeight: Math.min(700, windowHeight),
    backgroundColor: '#f5efe4',
    title: 'CNNbuddy',
    icon: appIconPath(),
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  // Folder access is a short-lived grant in the main process. Revoke it if the
  // document is replaced or the native window is destroyed, even after reload.
  win.webContents.on('did-start-navigation', (_event, _url, _inPlace, isMainFrame) => {
    if (!isMainFrame) return;
    if (workspaceService) workspaceService.closeFolder();
    commandRunner.cancel();
    void sandboxBrowser.close();
  });
  win.on('closed', () => {
    if (workspaceService) workspaceService.closeFolder();
    commandRunner.cancel();
    void sandboxBrowser.close();
    win = null;
  });

  // Open target=_blank / external links in the system browser, never in-app.
  win.on('close', (event) => {
    if (isQuitting || !tray || !keepRunningInTray) return; // opt-in: otherwise closing quits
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

registerWorkspaceIpc();
registerSandboxBrowserIpc();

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
  app.on('window-all-closed', () => {
    // Keep the backend alive only when the user opted in to tray background mode.
    if (!keepRunningInTray || !tray || isQuitting) app.quit();
  });
  app.on('before-quit', () => {
    isQuitting = true;
    if (tray) { tray.destroy(); tray = null; }
    commandRunner.killNow();
    killBackendTree();
  });
  app.on('quit', killBackendTree);
}
