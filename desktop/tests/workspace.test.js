'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const {
  LocalWorkspace,
  assertWorkspaceRootAllowed,
  isBlockedRelativePath,
  normalizeRelativePath,
} = require('../workspace');

function createTemp(prefix) {
  const base = process.platform === 'win32' ? os.homedir() : os.tmpdir();
  return fs.mkdtempSync(path.join(base, prefix));
}

function fixture(t) {
  const temp = createTemp('cnnbuddy-workspace-test-');
  const project = path.join(temp, 'sample-project');
  const backupRoot = path.join(temp, 'private-backups');
  fs.mkdirSync(path.join(project, 'src'), { recursive: true });
  fs.writeFileSync(path.join(project, 'src', 'app.py'), 'print("before")\n');
  fs.writeFileSync(path.join(project, 'README.md'), '# Sample\n');
  fs.writeFileSync(path.join(project, '.env'), 'TOKEN=do-not-show\n');
  if (process.platform !== 'win32') fs.writeFileSync(path.join(project, 'unportable:name.py'), 'should be skipped');
  fs.mkdirSync(path.join(project, '.git'), { recursive: true });
  fs.writeFileSync(path.join(project, '.git', 'config'), '[core]\n');
  fs.mkdirSync(path.join(project, 'node_modules', 'demo'), { recursive: true });
  fs.writeFileSync(path.join(project, 'node_modules', 'demo', 'index.js'), 'module.exports = 1;');
  t.after(() => fs.rmSync(temp, { recursive: true, force: true }));
  return { temp, project, backupRoot };
}

const TEST_BACKUP_KEY = Buffer.alloc(32, 0x5a);

function encryptTestBackup(text) {
  const iv = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv('aes-256-gcm', TEST_BACKUP_KEY, iv);
  const ciphertext = Buffer.concat([cipher.update(text, 'utf8'), cipher.final()]);
  return Buffer.concat([iv, cipher.getAuthTag(), ciphertext]);
}

function decryptTestBackup(payload) {
  if (payload.length < 28) throw new Error('invalid test backup');
  const iv = payload.subarray(0, 12);
  const tag = payload.subarray(12, 28);
  const decipher = crypto.createDecipheriv('aes-256-gcm', TEST_BACKUP_KEY, iv);
  decipher.setAuthTag(tag);
  return Buffer.concat([decipher.update(payload.subarray(28)), decipher.final()]).toString('utf8');
}

function service(backupRoot) {
  return new LocalWorkspace({ backupRoot, encryptBackup: encryptTestBackup, decryptBackup: decryptTestBackup });
}

test('relative paths normalize safely and reject traversal and absolute forms', () => {
  assert.equal(normalizeRelativePath('src/app.py'), 'src/app.py');
  assert.throws(() => normalizeRelativePath('../outside.txt'), /stay beneath/);
  assert.throws(() => normalizeRelativePath('src/../../outside.txt'), /stay beneath/);
  assert.throws(() => normalizeRelativePath('/etc/passwd'), /Absolute paths/);
  assert.throws(() => normalizeRelativePath('C:\\Windows\\win.ini'), /Absolute paths/);
  assert.throws(() => normalizeRelativePath('src\\..\\outside.txt'), /stay beneath/);
  assert.throws(() => normalizeRelativePath('src/file:stream.txt'), /portable file names/);
  assert.throws(() => normalizeRelativePath('src/CON.txt'), /portable file names/);
  assert.throws(() => normalizeRelativePath('src/trailing. '), /portable file names/);
  assert.throws(() => normalizeRelativePath('src/line\nbreak.py'), /portable file names/);
  assert.throws(() => normalizeRelativePath('bad\0name.py'), /valid file/);
});

test('sensitive files and directories are blocked by default', () => {
  assert.equal(isBlockedRelativePath('.env'), true);
  assert.equal(isBlockedRelativePath('config/.env.local'), true);
  assert.equal(isBlockedRelativePath('.ssh/id_ed25519'), true);
  assert.equal(isBlockedRelativePath('keys/private.pem'), true);
  assert.equal(isBlockedRelativePath('config/credentials.ini'), true);
  assert.equal(isBlockedRelativePath('config/api-token.txt'), true);
  assert.equal(isBlockedRelativePath('config/api_key.txt'), true);
  assert.equal(isBlockedRelativePath('config/password.env'), true);
  assert.equal(isBlockedRelativePath('config/production.env'), true);
  assert.equal(isBlockedRelativePath('config/oauth.json'), false);
  assert.equal(isBlockedRelativePath('Library/Preferences/app.plist'), true);
  assert.equal(isBlockedRelativePath('.git/config'), true);
  assert.equal(isBlockedRelativePath('src/tokenizer.py'), false);
  assert.equal(isBlockedRelativePath('src/main.py'), false);
  assert.equal(isBlockedRelativePath('.gitignore'), false);
});

test('project roots must not be filesystem roots, home roots, or system locations', () => {
  const temp = createTemp('cnnbuddy-root-test-');
  try {
    assert.equal(assertWorkspaceRootAllowed(temp), path.resolve(temp));
    assert.throws(() => assertWorkspaceRootAllowed(path.parse(temp).root), /drive or filesystem root/);
    assert.throws(() => assertWorkspaceRootAllowed(os.homedir()), /home folder/);

    const winPath = path.win32;
    const winOptions = {
      pathApi: winPath,
      platform: 'win32',
      osApi: { homedir: () => 'C:\\Users\\Alice' },
      env: {
        SystemRoot: 'C:\\Windows',
        ProgramFiles: 'C:\\Program Files',
        'ProgramFiles(x86)': 'C:\\Program Files (x86)',
        ProgramData: 'C:\\ProgramData',
        APPDATA: 'C:\\Users\\Alice\\AppData\\Roaming',
        LOCALAPPDATA: 'C:\\Users\\Alice\\AppData\\Local',
      },
    }
    assert.equal(assertWorkspaceRootAllowed('c:\\users\\alice\\Projects\\demo', winOptions), 'c:\\users\\alice\\Projects\\demo');
    assert.throws(() => assertWorkspaceRootAllowed('C:\\', winOptions), /drive or filesystem root/);
    assert.throws(() => assertWorkspaceRootAllowed('C:\\Windows\\System32', winOptions), /protected system/);
    assert.throws(() => assertWorkspaceRootAllowed('C:\\Users', winOptions), /home folder/);
    assert.throws(() => assertWorkspaceRootAllowed('C:\\Users\\Alice\\AppData\\Roaming\\CNNbuddy', winOptions), /protected system/);
    assert.throws(() => assertWorkspaceRootAllowed('\\\\server\\share\\Project', winOptions), /Network-share/);
  } finally {
    fs.rmSync(temp, { recursive: true, force: true });
  }
});

test('workspace remains locked until folder selection; lists only bounded safe text files', (t) => {
  const { project, backupRoot } = fixture(t);
  const workspace = service(backupRoot);
  assert.throws(() => workspace.listFiles(), /Choose a project folder/);

  const selected = workspace.chooseFolder(project);
  assert.equal(selected.name, 'sample-project');
  assert.ok(selected.files.some((item) => item.path === 'src/app.py'));
  assert.ok(selected.files.some((item) => item.path === 'README.md'));
  assert.ok(!selected.files.some((item) => item.path.includes('.env')));
  assert.ok(!selected.files.some((item) => item.path.includes('.git')));
  assert.ok(!selected.files.some((item) => item.path.includes('node_modules')));
  assert.ok(!selected.files.some((item) => item.path.includes('unportable:name.py')));
  if (process.platform !== 'win32') {
    assert.equal(fs.statSync(backupRoot).mode & 0o777, 0o700);
    assert.equal(fs.statSync(workspace.backupDir).mode & 0o777, 0o700);
  }
});

test('workspace refuses to initialize without OS-backed backup encryption callbacks', (t) => {
  const { backupRoot } = fixture(t);
  assert.throws(() => new LocalWorkspace({ backupRoot }), /OS-backed encryption is required/);
});

test('secure-backup encryption failures fail closed without writing the project file', async (t) => {
  const { project, backupRoot } = fixture(t);
  const workspace = new LocalWorkspace({
    backupRoot,
    encryptBackup: () => { throw new Error('secure storage unavailable'); },
    decryptBackup: () => { throw new Error('secure storage unavailable'); },
  });
  workspace.chooseFolder(project);
  const opened = workspace.readFile('src/app.py');
  await assert.rejects(() => workspace.applyFileChange({
    relativePath: opened.path, content: 'print("must not be written")\\n', expectedHash: opened.hash,
  }, async () => true), /encryption failed/);
  assert.equal(fs.readFileSync(path.join(project, 'src', 'app.py'), 'utf8'), opened.content);
  assert.deepEqual(fs.readdirSync(workspace.backupDir), []);
});

test('a symlinked private backup root is refused', (t) => {
  if (process.platform === 'win32') return t.skip('Symlink creation requires Windows developer mode or elevation.');
  const { temp, project } = fixture(t);
  const outsideBackups = path.join(temp, 'outside-backups');
  const linkedBackups = path.join(temp, 'linked-backups');
  fs.mkdirSync(outsideBackups);
  fs.symlinkSync(outsideBackups, linkedBackups, 'dir');
  const workspace = service(linkedBackups);
  assert.throws(() => workspace.chooseFolder(project), /private backup folder is not safe/);
});

test('reads stay within the approved folder and reject secrets, binary, oversized files, and symlinks', (t) => {
  const { temp, project, backupRoot } = fixture(t);
  const workspace = service(backupRoot);
  workspace.chooseFolder(project);
  assert.equal(workspace.readFile('src/app.py').content, 'print("before")\n');
  assert.throws(() => workspace.readFile('../outside.txt'), /stay beneath/);
  assert.throws(() => workspace.readFile('.env'), /blocked/);

  const apiSecret = 'this-is-a-fake-api-secret-value-12345';
  fs.writeFileSync(path.join(project, 'src', 'oauth.json'), JSON.stringify({ api_key: apiSecret }));
  assert.throws(() => workspace.readFile('src/oauth.json'), (error) => {
    assert.match(error.message, /likely credential assignment/);
    assert.equal(error.message.includes(apiSecret), false);
    return true;
  });

  fs.writeFileSync(path.join(project, 'src', 'binary.txt'), Buffer.from([0, 1, 2]));
  assert.throws(() => workspace.readFile('src/binary.txt'), /Binary files/);
  fs.writeFileSync(path.join(project, 'src', 'large.py'), 'x'.repeat(1024 * 1024 + 1));
  assert.throws(() => workspace.readFile('src/large.py'), /up to 1 MB/);

  const outside = path.join(temp, 'outside.py');
  fs.writeFileSync(outside, 'do not read');
  try {
    fs.symlinkSync(outside, path.join(project, 'src', 'linked.py'));
    assert.throws(() => workspace.readFile('src/linked.py'), /Symbolic links/);
    assert.ok(!workspace.listFiles().some((item) => item.path === 'src/linked.py'));
  } catch (error) {
    if (error.code !== 'EPERM' && error.code !== 'EACCES' && error.code !== 'ENOTSUP') throw error;
  }
});

test('cancelled edits do not write or create backups; approved edits require the exact opened version', async (t) => {
  const { project, backupRoot } = fixture(t);
  const workspace = service(backupRoot);
  workspace.chooseFolder(project);
  const opened = workspace.readFile('src/app.py');
  await assert.rejects(() => workspace.applyFileChange({
    relativePath: opened.path, content: 'password = "another-fake-secret-value-12345"', expectedHash: opened.hash,
  }, async () => true), /likely credential assignment/);
  await assert.rejects(() => workspace.applyFileChange({
    relativePath: opened.path, content: 'print(\0)\n', expectedHash: opened.hash,
  }, async () => true), /no NUL bytes/);
  await assert.rejects(() => workspace.applyFileChange({
    relativePath: opened.path, content: 'invalid \ud800', expectedHash: opened.hash,
  }, async () => true), /valid UTF-8 text/);

  const cancelled = await workspace.applyFileChange({
    relativePath: opened.path, content: 'print("cancelled")\n', expectedHash: opened.hash,
  }, async () => false);
  assert.equal(cancelled.cancelled, true);
  assert.equal(fs.readFileSync(path.join(project, 'src', 'app.py'), 'utf8'), opened.content);
  assert.deepEqual(workspace.listUndoHistory(), []);
  assert.equal(fs.readdirSync(workspace.backupDir).length, 0);

  fs.writeFileSync(path.join(project, 'src', 'app.py'), 'print("external edit")\n');
  await assert.rejects(() => workspace.applyFileChange({
    relativePath: opened.path, content: 'print("should not overwrite")\n', expectedHash: opened.hash,
  }, async () => true), /changed since you opened/);
  assert.equal(fs.readFileSync(path.join(project, 'src', 'app.py'), 'utf8'), 'print("external edit")\n');
});

test('approved changes are backed up, undo is confirmation-gated, and undo survives restart after reselecting', async (t) => {
  const { project, backupRoot } = fixture(t);
  const first = service(backupRoot);
  first.chooseFolder(project);
  const opened = first.readFile('src/app.py');
  const applied = await first.applyFileChange({
    relativePath: opened.path, content: 'print("after")\n', expectedHash: opened.hash,
  }, async (details) => {
    assert.equal(details.path, 'src/app.py');
    assert.equal(details.folderName, 'sample-project');
    return true;
  });
  assert.equal(applied.changed, true);
  const backupBytes = fs.readFileSync(path.join(first.backupDir, `${applied.undoId}.json`));
  assert.ok(backupBytes.subarray(0, 29).toString('ascii').startsWith('CNNBUDDY-WORKSPACE-BACKUP-V1:'));
  assert.equal(backupBytes.includes(Buffer.from('print("before")')), false);
  assert.equal(first.readFile('src/app.py').content, 'print("after")\n');
  assert.equal(first.listUndoHistory()[0].id, applied.undoId);

  const cancelledUndo = await first.undoFileChange(applied.undoId, async () => false);
  assert.equal(cancelledUndo.cancelled, true);
  assert.equal(first.readFile('src/app.py').content, 'print("after")\n');

  const restarted = service(backupRoot);
  assert.throws(() => restarted.listFiles(), /Choose a project folder/);
  const selected = restarted.chooseFolder(project);
  assert.equal(selected.undoHistory[0].id, applied.undoId);
  const restored = await restarted.undoFileChange(applied.undoId, async (details) => {
    assert.equal(details.undo, true);
    return true;
  });
  assert.equal(restored.changed, true);
  assert.equal(restarted.readFile('src/app.py').content, opened.content);
  assert.deepEqual(restarted.listUndoHistory(), []);
});

test('legacy plaintext restore points are encrypted before being exposed after reselection', async (t) => {
  const { project, backupRoot } = fixture(t);
  const first = service(backupRoot);
  first.chooseFolder(project);
  const opened = first.readFile('src/app.py');
  const applied = await first.applyFileChange({
    relativePath: opened.path, content: 'print("updated")\n', expectedHash: opened.hash,
  }, async () => true);
  const backupPath = path.join(first.backupDir, `${applied.undoId}.json`);
  const encrypted = fs.readFileSync(backupPath);
  const marker = Buffer.from('CNNBUDDY-WORKSPACE-BACKUP-V1:', 'ascii');
  const record = JSON.parse(decryptTestBackup(encrypted.subarray(marker.length)));
  const legacy = { ...record, originalContent: Buffer.from(record.originalBytes, 'base64').toString('utf8') };
  delete legacy.originalBytes;
  fs.writeFileSync(backupPath, JSON.stringify(legacy), { mode: 0o600 });

  const restarted = service(backupRoot);
  const selected = restarted.chooseFolder(project);
  assert.equal(selected.undoHistory[0].id, applied.undoId);
  const migrated = fs.readFileSync(backupPath);
  assert.ok(migrated.subarray(0, marker.length).equals(marker));
  assert.equal(migrated.includes(Buffer.from(opened.content)), false);
  await restarted.undoFileChange(applied.undoId, async () => true);
  assert.equal(restarted.readFile('src/app.py').content, opened.content);
});

test('undo restores exact original UTF-8 bytes, including a byte-order mark, after restart', async (t) => {
  const { project, backupRoot } = fixture(t);
  const filePath = path.join(project, 'src', 'app.py');
  const originalBytes = Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), Buffer.from('print("before")\r\n', 'utf8')]);
  fs.writeFileSync(filePath, originalBytes);
  const first = service(backupRoot);
  first.chooseFolder(project);
  const opened = first.readFile('src/app.py');
  assert.equal(opened.content, 'print("before")\r\n');
  const applied = await first.applyFileChange({
    relativePath: opened.path, content: 'print("after")\n', expectedHash: opened.hash,
  }, async () => true);

  const restarted = service(backupRoot);
  restarted.chooseFolder(project);
  await restarted.undoFileChange(applied.undoId, async () => true);
  assert.deepEqual(fs.readFileSync(filePath), originalBytes);
});

test('undo refuses to overwrite edits made after the approved change', async (t) => {
  const { project, backupRoot } = fixture(t);
  const workspace = service(backupRoot);
  workspace.chooseFolder(project);
  const opened = workspace.readFile('src/app.py');
  const result = await workspace.applyFileChange({
    relativePath: opened.path, content: 'print("agent change")\n', expectedHash: opened.hash,
  }, async () => true);
  fs.writeFileSync(path.join(project, 'src', 'app.py'), 'print("newer work")\n');
  await assert.rejects(() => workspace.undoFileChange(result.undoId, async () => true), /changed after the approved edit/);
  assert.equal(fs.readFileSync(path.join(project, 'src', 'app.py'), 'utf8'), 'print("newer work")\n');
});

test('replacing the selected project root with a symlink revokes listing and reads', (t) => {
  if (process.platform === 'win32') return t.skip('Symlink creation requires Windows developer mode or elevation.');
  const { temp, project, backupRoot } = fixture(t);
  const workspace = service(backupRoot);
  workspace.chooseFolder(project);
  const outside = path.join(temp, 'outside-project');
  fs.mkdirSync(outside);
  fs.writeFileSync(path.join(outside, 'private.py'), 'outside the grant');
  fs.renameSync(project, path.join(temp, 'moved-project'));
  fs.symlinkSync(outside, project, 'dir');
  assert.throws(() => workspace.listFiles(), /selected project folder changed location/);
  assert.throws(() => workspace.readFile('private.py'), /selected project folder changed location/);
});

test('closing the folder revokes further file access', (t) => {
  const { project, backupRoot } = fixture(t);
  const workspace = service(backupRoot);
  workspace.chooseFolder(project);
  workspace.closeFolder();
  assert.throws(() => workspace.readFile('src/app.py'), /Choose a project folder/);
});
