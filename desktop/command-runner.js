'use strict';

// Exact-argv process execution for the desktop workspace. No implicit shell
// is used (shell: false); an explicitly selected shell may interpret its args.
// No privilege elevation is requested, and every invocation is preceded by a
// native confirmation in main.js. Approved programs still run with the
// current user's permissions and may access outside the selected project.
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const { spawn, spawnSync } = require('child_process');

const MAX_ARGUMENTS = 64;
const MAX_ARGUMENT_BYTES = 32768;
const MAX_EXECUTABLE_BYTES = 512 * 1024 * 1024;
const MAX_OUTPUT_BYTES = 256 * 1024;
const DEFAULT_TIMEOUT_MS = 120000;
const ALLOWED_ENVIRONMENT = [
  'PATH', 'PATHEXT', 'SystemRoot', 'WINDIR', 'SystemDrive', 'ProgramFiles', 'ProgramFiles(x86)',
  'ComSpec', 'TEMP', 'TMP', 'TMPDIR', 'USERPROFILE', 'HOME', 'APPDATA', 'LOCALAPPDATA',
  'LANG', 'LC_ALL', 'LC_CTYPE', 'TERM',
];
const BLOCKED_ELEVATION_COMMANDS = new Set(['runas', 'runas.exe', 'sudo', 'su', 'pkexec', 'gksudo', 'kdesu']);
const CONTROL_CHARS = /[\u0000-\u001f\u007f]/;

function validateCommandArguments(executable, args, workingDirectory = '.') {
  if (typeof executable !== 'string' || !executable.trim() || executable.length > 2048 || CONTROL_CHARS.test(executable)) {
    throw new Error('Enter one executable name or absolute path without control characters.');
  }
  const executableName = executable.split(/[\\/]/).pop().toLowerCase();
  if (BLOCKED_ELEVATION_COMMANDS.has(executableName)) {
    throw new Error('Direct privilege-elevation commands are blocked. CNNbuddy never launches commands as an administrator.');
  }
  if (!Array.isArray(args) || args.length > MAX_ARGUMENTS || args.some((arg) => typeof arg !== 'string' || CONTROL_CHARS.test(arg))) {
    throw new Error(`Arguments must be an array of up to ${MAX_ARGUMENTS} plain text values; shell command strings are not accepted.`);
  }
  const argumentBytes = args.reduce((total, arg) => total + Buffer.byteLength(arg, 'utf8'), 0);
  if (argumentBytes > MAX_ARGUMENT_BYTES) throw new Error('The combined command arguments are too large.');
  if (typeof workingDirectory !== 'string' || workingDirectory.length > 500 || CONTROL_CHARS.test(workingDirectory)) {
    throw new Error('Choose a valid relative working folder inside the selected project.');
  }
  const cwdSegments = workingDirectory.replace(/\\/g, '/').split('/');
  if (workingDirectory.startsWith('/') || /^[a-z]:/i.test(workingDirectory)
      || cwdSegments.includes('..') || cwdSegments.some((segment) => /[<>:"|?*]/.test(segment))) {
    throw new Error('Choose a valid relative working folder inside the selected project.');
  }
  return { executable: executable.trim(), args: [...args], workingDirectory: workingDirectory || '.' };
}

function candidateExecutableNames(program, platform, pathApi) {
  if (platform !== 'win32') return [program];
  const extension = pathApi.extname(program).toLowerCase();
  if (extension && !['.exe', '.com'].includes(extension)) {
    throw new Error('Windows commands must resolve to an .exe or .com file; .bat and .cmd launchers are not run.');
  }
  return extension ? [program] : [`${program}.exe`, `${program}.com`];
}

function isAbsoluteProgram(program, pathApi) {
  return pathApi.isAbsolute(program);
}

function findExecutable(program, { platform = process.platform, env = process.env, fsApi = fs, pathApi = path } = {}) {
  const isAbsolute = isAbsoluteProgram(program, pathApi);
  if (!isAbsolute && (program.includes('/') || program.includes('\\') || program === '.' || program === '..')) {
    throw new Error('Use a command name from PATH or a full absolute executable path; relative executable paths are blocked.');
  }
  const names = candidateExecutableNames(program, platform, pathApi);
  const roots = isAbsolute ? [''] : String(env.PATH || '').split(pathApi.delimiter).filter(Boolean);
  for (const root of roots) {
    for (const name of names) {
      const candidate = isAbsolute ? name : pathApi.resolve(root.replace(/^"|"$/g, ''), name);
      try {
        const absolute = fsApi.realpathSync(candidate);
        const stat = fsApi.statSync(absolute);
        if (!stat.isFile()) continue;
        if (platform !== 'win32' && (stat.mode & 0o111) === 0) continue;
        return { path: absolute, sizeBytes: stat.size, modifiedMs: stat.mtimeMs, inode: stat.ino };
      } catch {}
    }
  }
  throw new Error('Could not find a runnable executable by that name. On Windows, .bat and .cmd commands are not supported.');
}

async function sha256File(filename, fsApi = fs) {
  const stat = fsApi.statSync(filename);
  if (!stat.isFile() || stat.size > MAX_EXECUTABLE_BYTES) {
    throw new Error('The selected executable is not a regular file or is larger than the safety limit.');
  }
  const hash = crypto.createHash('sha256');
  let bytes = 0;
  for await (const chunk of fsApi.createReadStream(filename)) {
    bytes += chunk.length;
    if (bytes > MAX_EXECUTABLE_BYTES) throw new Error('The executable changed or exceeded the safety limit while it was being checked.');
    hash.update(chunk);
  }
  return hash.digest('hex');
}

function safeEnvironment(env = process.env) {
  const result = {};
  for (const name of ALLOWED_ENVIRONMENT) {
    if (typeof env[name] === 'string') result[name] = env[name];
  }
  return result;
}

function getIntegrityLevel(output) {
  const matches = [...String(output).matchAll(/S-1-16-(\d+)/g)].map((match) => Number(match[1]));
  return matches.length ? Math.max(...matches) : null;
}

function assertNotElevated({ platform = process.platform, env = process.env, spawnSyncFn = spawnSync, pathApi = path } = {}) {
  if (platform !== 'win32') {
    if (typeof process.geteuid === 'function' && process.geteuid() === 0) {
      throw new Error('Command execution is disabled when CNNbuddy is running as root.');
    }
    return;
  }
  const windowsRoot = env.SystemRoot || env.WINDIR;
  if (!windowsRoot) throw new Error('Could not verify the Windows privilege level; command execution is disabled.');
  const whoami = pathApi.join(windowsRoot, 'System32', 'whoami.exe');
  const result = spawnSyncFn(whoami, ['/groups'], { encoding: 'utf8', windowsHide: true, timeout: 5000 });
  if (result.error || result.status !== 0) throw new Error('Could not verify the Windows privilege level; command execution is disabled.');
  const level = getIntegrityLevel(`${result.stdout || ''}\n${result.stderr || ''}`);
  if (level === null) throw new Error('Could not verify the Windows integrity level; command execution is disabled.');
  if (level >= 12288) throw new Error('Commands cannot run from an elevated CNNbuddy process. Close CNNbuddy and relaunch it normally.');
}

async function prepareCommand(request, workspace, options = {}) {
  const normalized = validateCommandArguments(request?.executable, request?.args, request?.workingDirectory);
  const working = workspace.resolveDirectory(normalized.workingDirectory);
  const executable = findExecutable(normalized.executable, options);
  const sha256 = await sha256File(executable.path, options.fsApi || fs);
  const finalStat = (options.fsApi || fs).statSync(executable.path);
  if (finalStat.size !== executable.sizeBytes || finalStat.mtimeMs !== executable.modifiedMs) {
    throw new Error('The executable changed while it was being reviewed. Try again.');
  }
  return {
    executable: executable.path,
    args: normalized.args,
    workingDirectory: working.path,
    workingDirectoryAbsolute: working.absolutePath,
    sha256,
    environmentNames: ALLOWED_ENVIRONMENT.filter((name) => typeof (options.env || process.env)[name] === 'string'),
  };
}

async function verifyPreparedExecutable(prepared, options = {}) {
  const fsApi = options.fsApi || fs;
  const pathApi = options.pathApi || path;
  const platform = options.platform || process.platform;
  const currentRealPath = fsApi.realpathSync(prepared.executable);
  if (platform === 'win32'
      ? currentRealPath.toLowerCase() !== prepared.executable.toLowerCase()
      : currentRealPath !== prepared.executable) {
    throw new Error('The executable changed location while awaiting approval; nothing was run.');
  }
  const currentHash = await sha256File(currentRealPath, fsApi);
  if (currentHash !== prepared.sha256) throw new Error('The executable changed while awaiting approval; nothing was run.');
}

function formatCommandPreview(prepared) {
  return JSON.stringify({
    executable: prepared.executable,
    arguments: prepared.args,
    workingDirectory: prepared.workingDirectoryAbsolute,
    executableSha256: prepared.sha256,
  }, null, 2);
}

class CommandRunner {
  constructor({ platform = process.platform, env = process.env, spawnFn = spawn, killProcessFn = (pid, signal) => process.kill(pid, signal), timeoutMs = DEFAULT_TIMEOUT_MS, maxOutputBytes = MAX_OUTPUT_BYTES, killGraceMs = 2000 } = {}) {
    this.platform = platform;
    this.env = env;
    this.spawnFn = spawnFn;
    this.killProcessFn = killProcessFn;
    this.timeoutMs = timeoutMs;
    this.maxOutputBytes = maxOutputBytes;
    this.killGraceMs = killGraceMs;
    this.active = null;
    this.pendingTerminations = new Set();
  }

  run(prepared) {
    if (this.active) throw new Error('A command is already running. Wait for it or cancel it first.');
    const runEnv = safeEnvironment(this.env);
    return new Promise((resolve, reject) => {
      let child;
      try {
        child = this.spawnFn(prepared.executable, prepared.args, {
          cwd: prepared.workingDirectoryAbsolute,
          env: runEnv,
          shell: false,
          windowsHide: true,
          detached: this.platform !== 'win32',
          stdio: ['ignore', 'pipe', 'pipe'],
        });
      } catch (error) {
        reject(new Error(`Could not start the approved command: ${error.message}`));
        return;
      }

      const state = { child, canceled: false, timedOut: false, terminating: false, outputChunks: [], outputBytes: 0, truncated: false, seenStreams: new Set(), killTimer: null };
      this.active = state;
      let settled = false;
      const finish = (result) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        // Keep an already-scheduled process-tree escalation alive even if the
        // direct child closes first; descendants can outlive it after SIGTERM.
        if (this.active === state) this.active = null;
        resolve({
          ...result,
          canceled: state.canceled,
          timedOut: state.timedOut,
          truncated: state.truncated,
          output: Buffer.concat(state.outputChunks).toString('utf8'),
        });
      };
      const append = (channel, data) => {
        if (state.outputBytes >= this.maxOutputBytes) {
          state.truncated = true;
          return;
        }
        const prefix = state.seenStreams.has(channel) ? Buffer.alloc(0) : Buffer.from(`\n[${channel}]\n`, 'utf8');
        state.seenStreams.add(channel);
        const combined = Buffer.concat([prefix, Buffer.from(data)]);
        const remaining = this.maxOutputBytes - state.outputBytes;
        const kept = combined.subarray(0, remaining);
        state.outputChunks.push(kept);
        state.outputBytes += kept.length;
        if (kept.length < combined.length) state.truncated = true;
      };
      child.stdout?.on('data', (chunk) => append('stdout', chunk));
      child.stderr?.on('data', (chunk) => append('stderr', chunk));
      child.once('error', (error) => finish({ exitCode: null, signal: null, error: `Could not start the approved command: ${error.message}` }));
      child.once('close', (code, signal) => finish({ exitCode: code, signal, error: null }));
      const timer = setTimeout(() => {
        state.timedOut = true;
        this._terminate(state);
      }, this.timeoutMs);
    });
  }

  cancel() {
    if (!this.active || this.active.terminating) return false;
    this.active.canceled = true;
    this._terminate(this.active);
    return true;
  }

  killNow() {
    const states = new Set(this.pendingTerminations);
    if (this.active) states.add(this.active);
    if (!states.size) return false;
    for (const state of states) {
      state.canceled = true;
      if (state.killTimer) clearTimeout(state.killTimer);
      state.killTimer = null;
      this.pendingTerminations.delete(state);
      this._killImmediately(state);
    }
    return true;
  }

  _killImmediately(state) {
    const child = state.child;
    if (this.platform === 'win32' && Number.isInteger(child.pid)) {
      const root = this.env.SystemRoot || this.env.WINDIR;
      if (root) {
        try {
          const killer = spawn(path.join(root, 'System32', 'taskkill.exe'),
            ['/PID', String(child.pid), '/T', '/F'],
            { windowsHide: true, shell: false, stdio: 'ignore' });
          killer.unref();
        } catch {}
      }
      try { child.kill('SIGKILL'); } catch {}
      return;
    }
    if (Number.isInteger(child.pid)) {
      try { this.killProcessFn(-child.pid, 'SIGKILL'); } catch { try { child.kill('SIGKILL'); } catch {} }
    } else {
      try { child.kill('SIGKILL'); } catch {}
    }
  }

  _terminate(state) {
    if (state.terminating) return;
    state.terminating = true;
    const child = state.child;
    if (this.platform === 'win32' && Number.isInteger(child.pid)) {
      const root = this.env.SystemRoot || this.env.WINDIR;
      if (root) {
        try {
          const taskkillPath = path.join(root, 'System32', 'taskkill.exe');
          const killer = spawn(taskkillPath, ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, shell: false, stdio: 'ignore' });
          killer.unref();
        } catch {}
      }
      this.pendingTerminations.add(state);
      state.killTimer = setTimeout(() => {
        state.killTimer = null;
        this.pendingTerminations.delete(state);
        try { child.kill('SIGKILL'); } catch {}
      }, this.killGraceMs);
      return;
    }
    if (Number.isInteger(child.pid)) {
      try { this.killProcessFn(-child.pid, 'SIGTERM'); } catch { try { child.kill('SIGTERM'); } catch {} }
      this.pendingTerminations.add(state);
      state.killTimer = setTimeout(() => {
        state.killTimer = null;
        this.pendingTerminations.delete(state);
        try { this.killProcessFn(-child.pid, 'SIGKILL'); } catch { try { child.kill('SIGKILL'); } catch {} }
      }, this.killGraceMs);
    } else {
      try { child.kill(); } catch {}
    }
  }
}

module.exports = {
  ALLOWED_ENVIRONMENT,
  BLOCKED_ELEVATION_COMMANDS,
  CommandRunner,
  DEFAULT_TIMEOUT_MS,
  MAX_ARGUMENTS,
  MAX_OUTPUT_BYTES,
  assertNotElevated,
  findExecutable,
  formatCommandPreview,
  getIntegrityLevel,
  prepareCommand,
  safeEnvironment,
  sha256File,
  validateCommandArguments,
  verifyPreparedExecutable,
};
