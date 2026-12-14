'use strict';

const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { PassThrough } = require('node:stream');
const test = require('node:test');
const {
  CommandRunner,
  assertNotElevated,
  findExecutable,
  formatCommandPreview,
  getIntegrityLevel,
  prepareCommand,
  safeEnvironment,
  sha256File,
  validateCommandArguments,
  verifyPreparedExecutable,
} = require('../command-runner');

function tempDir(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnnbuddy-command-test-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}

test('command input is exact argv, bounded, and refuses control characters and direct elevation tools', () => {
  assert.deepEqual(validateCommandArguments('node', ['--version'], '.'), {
    executable: 'node', args: ['--version'], workingDirectory: '.',
  });
  assert.throws(() => validateCommandArguments('node', 'node --version', '.'), /array/);
  assert.throws(() => validateCommandArguments('node', ['hello\nworld'], '.'), /plain text/);
  assert.throws(() => validateCommandArguments('sudo', [], '.'), /elevation/);
  assert.throws(() => validateCommandArguments('C:\\Windows\\System32\\runas.exe', [], '.'), /elevation/);
  assert.throws(() => validateCommandArguments('node', Array(65).fill('x'), '.'), /up to 64/);
  assert.throws(() => validateCommandArguments('node', ['x'.repeat(32769)], '.'), /too large/);
  assert.throws(() => validateCommandArguments('node', [], '../outside'), /relative working folder/);
});

test('PATH lookup resolves a regular executable and refuses relative paths and Windows script launchers', (t) => {
  const dir = tempDir(t);
  const program = path.join(dir, 'safe-tool');
  fs.writeFileSync(program, '#!/bin/sh\nexit 0\n', { mode: 0o700 });
  assert.equal(findExecutable('safe-tool', { env: { PATH: dir } }).path, fs.realpathSync(program));
  assert.throws(() => findExecutable('./safe-tool', { env: { PATH: dir } }), /relative executable/);

  const winDir = path.win32.join('C:\\Tools');
  const fakeFs = {
    realpathSync(filename) { return filename; },
    statSync(filename) { return { isFile: () => true, size: 10, mode: 0o777, mtimeMs: 1 }; },
  };
  assert.throws(() => findExecutable('npm.cmd', { platform: 'win32', env: { PATH: winDir }, fsApi: fakeFs, pathApi: path.win32 }), /\.exe or \.com/);
});

test('child environment is allowlisted and integrity checks fail closed', () => {
  const env = safeEnvironment({ PATH: '/bin', HOME: '/home/user', OPENAI_API_KEY: 'secret', SSH_AUTH_SOCK: '/tmp/key' });
  assert.equal(env.PATH, '/bin');
  assert.equal(env.HOME, '/home/user');
  assert.equal('OPENAI_API_KEY' in env, false);
  assert.equal('SSH_AUTH_SOCK' in env, false);

  assert.equal(getIntegrityLevel('Mandatory Label\\t\\tMedium Mandatory Level\\t\\tS-1-16-8192'), 8192);
  assert.equal(getIntegrityLevel('S-1-16-8192\nS-1-16-12288'), 12288);
  assert.throws(() => assertNotElevated({
    platform: 'win32', env: { SystemRoot: 'C:\\Windows' },
    spawnSyncFn: () => ({ status: 0, stdout: 'S-1-16-12288' }), pathApi: path.win32,
  }), /elevated/);
  assert.throws(() => assertNotElevated({
    platform: 'win32', env: { SystemRoot: 'C:\\Windows' },
    spawnSyncFn: () => ({ status: 0, stdout: 'no integrity label' }), pathApi: path.win32,
  }), /could not verify/i);
  assert.doesNotThrow(() => assertNotElevated({
    platform: 'win32', env: { SystemRoot: 'C:\\Windows' },
    spawnSyncFn: () => ({ status: 0, stdout: 'S-1-16-8192' }), pathApi: path.win32,
  }));
});

test('preparation binds the exact executable hash and working directory', async (t) => {
  const dir = tempDir(t);
  const executable = process.execPath;
  const workspace = { resolveDirectory: (relative) => ({ path: relative, absolutePath: dir }) };
  const prepared = await prepareCommand({ executable, args: ['--version'], workingDirectory: '.' }, workspace);
  assert.equal(prepared.executable, fs.realpathSync(executable));
  assert.equal(prepared.workingDirectoryAbsolute, dir);
  assert.equal(prepared.sha256, await sha256File(executable));
  assert.match(formatCommandPreview(prepared), /executableSha256/);
  await verifyPreparedExecutable(prepared);

  const changed = { ...prepared, sha256: '0'.repeat(64) };
  await assert.rejects(() => verifyPreparedExecutable(changed), /changed while awaiting approval/);
});

function fakeChild() {
  const child = new EventEmitter();
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  child.killCalls = [];
  child.kill = (signal) => {
    child.killCalls.push(signal);
    setImmediate(() => {
      child.stdout.end();
      child.stderr.end();
      child.emit('close', null, signal || 'SIGTERM');
    });
    return true;
  };
  return child;
}

test('runner starts with shell disabled, applies output caps, and reports exact status', async () => {
  const child = fakeChild();
  let commandArgs;
  const runner = new CommandRunner({
    platform: 'linux', env: { PATH: '/bin', HOME: '/home/user', SECRET: 'no' }, maxOutputBytes: 32,
    spawnFn: (executable, args, options) => {
      commandArgs = { executable, args, options };
      setImmediate(() => {
        child.stdout.write('hello from stdout');
        child.stderr.write('and stderr text that is long');
        child.stdout.end(); child.stderr.end();
        child.emit('close', 7, null);
      });
      return child;
    },
  });
  const result = await runner.run({ executable: '/usr/bin/node', args: ['--version'], workingDirectoryAbsolute: '/tmp' });
  assert.equal(commandArgs.executable, '/usr/bin/node');
  assert.deepEqual(commandArgs.args, ['--version']);
  assert.equal(commandArgs.options.shell, false);
  assert.equal(commandArgs.options.stdio[0], 'ignore');
  assert.equal(commandArgs.options.env.SECRET, undefined);
  assert.equal(result.exitCode, 7);
  assert.equal(result.truncated, true);
  assert.ok(Buffer.byteLength(result.output) <= 32);
  assert.match(result.output, /stdout/);
});

test('runner cancellation stops an active child and timeout is reported', async () => {
  const child = fakeChild();
  const runner = new CommandRunner({ platform: 'win32', env: {}, timeoutMs: 5000, spawnFn: () => child });
  const pending = runner.run({ executable: 'tool.exe', args: [], workingDirectoryAbsolute: 'C:\\project' });
  assert.equal(runner.cancel(), true);
  const canceled = await pending;
  assert.equal(canceled.canceled, true);
  assert.equal(runner.cancel(), false);

  const timeoutChild = fakeChild();
  const timedRunner = new CommandRunner({ platform: 'win32', env: {}, timeoutMs: 5, spawnFn: () => timeoutChild });
  const timedOut = await timedRunner.run({ executable: 'tool.exe', args: [], workingDirectoryAbsolute: 'C:\\project' });
  assert.equal(timedOut.timedOut, true);
});

test('forced shutdown kills a process tree after the direct child closes before grace expiry', async () => {
  const child = fakeChild();
  child.pid = 24680;
  const signals = [];
  const runner = new CommandRunner({
    platform: 'linux',
    env: {},
    killGraceMs: 10_000,
    spawnFn: () => child,
    killProcessFn: (pid, signal) => {
      signals.push([pid, signal]);
      if (signal === 'SIGTERM') {
        setImmediate(() => {
          child.stdout.end();
          child.stderr.end();
          child.emit('close', null, signal);
        });
      }
    },
  });
  const pending = runner.run({ executable: '/usr/bin/tool', args: [], workingDirectoryAbsolute: '/tmp' });
  assert.equal(runner.cancel(), true);
  await pending;
  assert.equal(runner.active, null);
  assert.equal(runner.killNow(), true);
  assert.equal(runner.killNow(), false);
  assert.deepEqual(signals, [[-24680, 'SIGTERM'], [-24680, 'SIGKILL']]);
  assert.equal(runner.pendingTerminations.size, 0);
});

test('process-tree cancellation escalates even when the direct child exits after SIGTERM', async () => {
  const child = fakeChild();
  child.pid = 12345;
  const signals = [];
  const runner = new CommandRunner({
    platform: 'linux',
    env: {},
    killGraceMs: 5,
    spawnFn: () => child,
    killProcessFn: (pid, signal) => {
      signals.push([pid, signal]);
      if (signal === 'SIGTERM') {
        setImmediate(() => {
          child.stdout.end();
          child.stderr.end();
          child.emit('close', null, signal);
        });
      }
    },
  });
  const pending = runner.run({ executable: '/usr/bin/tool', args: [], workingDirectoryAbsolute: '/tmp' });
  assert.equal(runner.cancel(), true);
  const result = await pending;
  assert.equal(result.canceled, true);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.deepEqual(signals, [[-12345, 'SIGTERM'], [-12345, 'SIGKILL']]);
});
