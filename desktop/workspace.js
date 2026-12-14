'use strict';

// Narrow, review-first filesystem boundary for the Electron coding workspace.
// Only text files below one folder the user picked are visible; the renderer
// never receives Node's fs or an arbitrary absolute-path API.
const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { TextDecoder } = require('util');
const { findSensitiveContent } = require('./secret-scan');

const MAX_FILE_BYTES = 1024 * 1024;
const MAX_FILES = 600;
const MAX_DEPTH = 8;
const MAX_UNDO_RECORDS = 20;
const MAX_VISITED_ENTRIES = 10000;
const MAX_BACKUP_RECORD_BYTES = MAX_FILE_BYTES * 6 + 4096;
const MAX_ORIGINAL_BASE64_LENGTH = Math.ceil(MAX_FILE_BYTES / 3) * 4;
const HEX_SHA256 = /^[a-f0-9]{64}$/i;
const UUID = /^[a-f0-9-]{36}$/i;
const BACKUP_MAGIC = Buffer.from('CNNBUDDY-WORKSPACE-BACKUP-V1:', 'ascii');

class SensitiveFileContentError extends Error {
  constructor(matches) {
    const labels = matches.map((match) => match.label).slice(0, 3).join(', ');
    super(`This file may contain ${labels}. It is blocked by the local credential check; matched values are not shown.`);
    this.name = 'SensitiveFileContentError';
    this.code = 'SENSITIVE_CONTENT_BLOCKED';
  }
}

const BLOCKED_DIRS = new Set([
  '.git', '.hg', '.svn', '.ssh', '.aws', '.azure', '.gnupg', '.kube', '.config',
  '.local', '.cache', '.npm', '.cargo', '.rustup', '.docker', '.password-store',
  '.mozilla', '.thunderbird', '.pki', '.venv', 'venv', 'env', 'node_modules',
  '__pycache__', 'appdata', 'application data', 'local settings', 'library',
  'program files', 'program files (x86)', 'programdata', 'system32',
  'proc', 'sys', 'dev',
]);
const SKIPPED_DIRS = new Set([
  ...BLOCKED_DIRS, 'build', 'dist', 'target', '.next', '.cache', '.output',
  '.pytest_cache', '.mypy_cache', '.ruff_cache',
]);
const BLOCKED_FILES = new Set([
  '.npmrc', '.pypirc', '.netrc', 'credentials', 'credentials.json',
  'secrets', 'secrets.json', 'id_rsa', 'id_ed25519', 'id_ecdsa',
  'authorized_keys', 'known_hosts',
]);
const SECRET_EXTENSIONS = new Set(['.pem', '.key', '.ppk', '.asc', '.gpg', '.pgp', '.p12', '.pfx', '.p7b', '.p7c', '.jks', '.kdbx']);
const TEXT_EXTENSIONS = new Set([
  '.c', '.cc', '.cpp', '.cs', '.cjs', '.css', '.go', '.h', '.hpp', '.htm', '.html',
  '.ini', '.java', '.js', '.json', '.jsx', '.kt', '.less', '.lua', '.m', '.md',
  '.mjs', '.php', '.pl', '.ps1', '.py', '.rb', '.rs', '.sass', '.scss', '.sh',
  '.sql', '.svelte', '.swift', '.toml', '.ts', '.tsx', '.txt', '.vue', '.xml',
  '.yaml', '.yml', '.zsh', '.lock', '.cfg', '.conf', '.csv', '.bat', '.cmd',
]);
const TEXT_BASENAMES = new Set([
  '.editorconfig', '.gitignore', '.npmignore', '.dockerignore', '.prettierrc',
  'dockerfile', 'makefile', 'procfile', 'license', 'notice', 'readme', 'changelog',
  'requirements', 'requirements.txt', 'justfile', 'gemfile', 'rakefile',
]);

function pathIsWithin(root, candidate, pathApi = path) {
  const relative = pathApi.relative(root, candidate);
  return relative === '' || (relative !== '..' && !relative.startsWith(`..${pathApi.sep}`) && !pathApi.isAbsolute(relative));
}

function normalizeRelativePath(rawPath) {
  if (typeof rawPath !== 'string' || rawPath.length === 0 || rawPath.length > 500 || rawPath.includes('\0')) {
    throw new Error('Choose a valid file inside the selected project folder.');
  }
  const slashPath = rawPath.replace(/\\/g, '/');
  if (slashPath.startsWith('/') || /^[a-z]:/i.test(slashPath) || slashPath.startsWith('//')) {
    throw new Error('Absolute paths are not allowed in the local workspace.');
  }
  const segments = slashPath.split('/');
  if (segments.some((segment) => !segment || segment === '.' || segment === '..'
      || /[<>:"|?*]/.test(segment) || /[\u0001-\u001f\u007f]/.test(segment) || /[ .]$/.test(segment)
      || /^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?$/i.test(segment))) {
    throw new Error('The file path must stay beneath the selected project folder and use portable file names.');
  }
  return segments.join('/');
}

function isBlockedRelativePath(relativePath) {
  const normalized = normalizeRelativePath(relativePath);
  const segments = normalized.split('/').map((segment) => segment.toLowerCase());
  const basename = segments[segments.length - 1];
  if (segments.some((segment) => BLOCKED_DIRS.has(segment))) return true;
  if (basename === '.env' || basename.startsWith('.env.') || basename.endsWith('.env')) return true;
  if (BLOCKED_FILES.has(basename)
      || /(^|[._-])(secret|secrets|credential|credentials|token|tokens|passwords?|passwd|passphrase|api[-_.]?key|access[-_.]?key|private[-_.]?key)([._-]|$)/.test(basename)) return true;
  const extension = path.posix.extname(basename);
  return SECRET_EXTENSIONS.has(extension);
}

function isTextFileName(relativePath) {
  if (isBlockedRelativePath(relativePath)) return false;
  const basename = path.posix.basename(relativePath).toLowerCase();
  return TEXT_BASENAMES.has(basename) || TEXT_EXTENSIONS.has(path.posix.extname(basename));
}

function hashBytes(value) {
  return crypto.createHash('sha256').update(value).digest('hex');
}

function comparePath(a, b, pathApi, platform) {
  const first = pathApi.resolve(a);
  const second = pathApi.resolve(b);
  if (platform === 'win32') return first.toLowerCase() === second.toLowerCase();
  return first === second;
}

function assertWorkspaceRootAllowed(root, { pathApi = path, osApi = os, platform = process.platform, env = process.env } = {}) {
  const absoluteRoot = pathApi.resolve(root);
  const filesystemRoot = pathApi.parse(absoluteRoot).root;
  if (comparePath(absoluteRoot, filesystemRoot, pathApi, platform)) {
    throw new Error('Choose a project folder, not a drive or filesystem root.');
  }
  if (platform === 'win32' && absoluteRoot.startsWith('\\\\')) {
    throw new Error('Network-share and device paths are not available in the local coding workspace. Choose a local disk folder.');
  }

  const home = osApi.homedir && osApi.homedir();
  if (home) {
    const absoluteHome = pathApi.resolve(home);
    // A workspace cannot be the entire home directory or an ancestor that
    // would expose multiple projects and private profile folders.
    if (pathIsWithin(absoluteRoot, absoluteHome, pathApi)) {
      throw new Error('Choose one project folder, not your home folder or a parent of it.');
    }
  }

  const protectedRoots = platform === 'win32'
    ? [env.SystemRoot, env.WINDIR, env.ProgramFiles, env['ProgramFiles(x86)'], env.ProgramData,
       env.APPDATA, env.LOCALAPPDATA].filter(Boolean)
    : platform === 'darwin'
      ? ['/System', '/Library', '/Applications', '/private/etc', '/private/var', '/private/tmp', '/root']
      : ['/etc', '/usr', '/var', '/boot', '/proc', '/sys', '/dev', '/bin', '/sbin', '/lib', '/lib64', '/opt', '/root'];
  for (const protectedRoot of protectedRoots) {
    const absoluteProtected = pathApi.resolve(protectedRoot);
    if (pathIsWithin(absoluteProtected, absoluteRoot, pathApi) || pathIsWithin(absoluteRoot, absoluteProtected, pathApi)) {
      throw new Error('That folder overlaps a protected system or application-data location. Choose a project folder instead.');
    }
  }

  const rootName = pathApi.basename(absoluteRoot).toLowerCase();
  if (BLOCKED_DIRS.has(rootName)) {
    throw new Error('That folder is protected by default. Choose a source-code project folder instead.');
  }
  return absoluteRoot;
}

class LocalWorkspace {
  constructor({ backupRoot, encryptBackup, decryptBackup, fsApi = fs, pathApi = path, osApi = os, platform = process.platform, env = process.env } = {}) {
    if (typeof backupRoot !== 'string' || !backupRoot) throw new Error('A private local backup folder is required.');
    if (typeof encryptBackup !== 'function' || typeof decryptBackup !== 'function') {
      throw new Error('OS-backed encryption is required before the local workspace can use undo backups.');
    }
    this.encryptBackup = encryptBackup;
    this.decryptBackup = decryptBackup;
    this.fs = fsApi;
    this.path = pathApi;
    this.os = osApi;
    this.platform = platform;
    this.env = env;
    this.backupRoot = pathApi.resolve(backupRoot);
    this.backupRootReal = null;
    this.root = null;
    this.backupDir = null;
    this.records = new Map();
  }

  chooseFolder(folderPath) {
    if (typeof folderPath !== 'string' || !folderPath) throw new Error('Choose a project folder.');
    const realRoot = this.fs.realpathSync(folderPath);
    if (!this.fs.statSync(realRoot).isDirectory()) throw new Error('Choose a folder, not a file.');
    assertWorkspaceRootAllowed(realRoot, {
      pathApi: this.path, osApi: this.os, platform: this.platform, env: this.env,
    });
    const rootRelative = this.path.relative(this.path.parse(realRoot).root, realRoot);
    if (isBlockedRelativePath(rootRelative.split(this.path.sep).join('/'))) {
      throw new Error('That folder is protected by default. Choose a source-code project folder instead.');
    }

    const stableRoot = this.platform === 'win32' ? realRoot.toLowerCase() : realRoot;
    const workspaceId = hashBytes(stableRoot).slice(0, 32);
    this.fs.mkdirSync(this.backupRoot, { recursive: true, mode: 0o700 });
    const backupRootStat = this.fs.lstatSync(this.backupRoot);
    if (backupRootStat.isSymbolicLink() || !backupRootStat.isDirectory()) {
      throw new Error('CNNbuddy’s private backup folder is not safe to use.');
    }
    const realBackupRoot = this.fs.realpathSync(this.backupRoot);
    if (this.platform !== 'win32') this.fs.chmodSync(realBackupRoot, 0o700);
    let backupDir = this.path.join(realBackupRoot, workspaceId);
    this.fs.mkdirSync(backupDir, { recursive: true, mode: 0o700 });
    if (this.fs.lstatSync(backupDir).isSymbolicLink() || !this.fs.statSync(backupDir).isDirectory()) {
      throw new Error('CNNbuddy’s private backup folder is not safe to use.');
    }
    backupDir = this.fs.realpathSync(backupDir);
    if (!pathIsWithin(realBackupRoot, backupDir, this.path)) {
      throw new Error('CNNbuddy’s private backup folder resolves outside its user-data directory.');
    }
    if (this.platform !== 'win32') this.fs.chmodSync(backupDir, 0o700);
    this.backupRootReal = realBackupRoot;
    this.root = realRoot;
    this.backupDir = backupDir;
    this._loadRecords();
    return {
      name: this.path.basename(realRoot),
      path: realRoot,
      files: this.listFiles(),
      undoHistory: this.listUndoHistory(),
    };
  }

  closeFolder() {
    this.root = null;
    this.backupRootReal = null;
    this.backupDir = null;
    this.records.clear();
    return { closed: true };
  }

  _assertBackupStorage() {
    if (!this.backupRootReal || !this.backupDir) throw new Error('The private local backup folder is not available.');
    const rootStat = this.fs.lstatSync(this.backupRoot);
    if (rootStat.isSymbolicLink() || !rootStat.isDirectory()) {
      throw new Error('CNNbuddy’s private backup folder is not safe to use.');
    }
    const currentRoot = this.fs.realpathSync(this.backupRoot);
    if (!comparePath(currentRoot, this.backupRootReal, this.path, this.platform)) {
      throw new Error('CNNbuddy’s private backup folder changed location; no file action was performed.');
    }
    const directoryStat = this.fs.lstatSync(this.backupDir);
    if (directoryStat.isSymbolicLink() || !directoryStat.isDirectory()) {
      throw new Error('CNNbuddy’s private backup folder is not safe to use.');
    }
    const currentDirectory = this.fs.realpathSync(this.backupDir);
    if (!comparePath(currentDirectory, this.backupDir, this.path, this.platform)
        || !pathIsWithin(currentRoot, currentDirectory, this.path)) {
      throw new Error('CNNbuddy’s private backup folder resolves outside its user-data directory.');
    }
  }

  _assertProjectRoot() {
    try {
      const stat = this.fs.lstatSync(this.root);
      if (stat.isSymbolicLink() || !stat.isDirectory()
          || !comparePath(this.fs.realpathSync(this.root), this.root, this.path, this.platform)) {
        throw new Error('The selected project folder changed location. Choose it again before continuing.');
      }
    } catch (error) {
      if (error.message && error.message.startsWith('The selected project folder')) throw error;
      throw new Error('The selected project folder moved or is no longer available. Choose it again before continuing.');
    }
  }

  _requireRoot() {
    if (!this.root || !this.backupDir) throw new Error('Choose a project folder first.');
    this._assertProjectRoot();
    this._assertBackupStorage();
    return this.root;
  }

  _resolve(relativePath, { allowMissing = false } = {}) {
    const root = this._requireRoot();
    const normalized = normalizeRelativePath(relativePath);
    if (isBlockedRelativePath(normalized)) throw new Error('This path is blocked because it may contain credentials or system data.');
    if (!isTextFileName(normalized)) throw new Error('Only recognized text/code files are available in this workspace.');

    const segments = normalized.split('/');
    let cursor = root;
    for (let index = 0; index < segments.length; index += 1) {
      cursor = this.path.join(cursor, segments[index]);
      if (!pathIsWithin(root, cursor, this.path)) throw new Error('The file path must stay beneath the selected project folder.');
      let stat;
      try {
        stat = this.fs.lstatSync(cursor);
      } catch (error) {
        if (allowMissing && error.code === 'ENOENT' && index === segments.length - 1) break;
        throw new Error('That file no longer exists inside the selected project folder.');
      }
      if (stat.isSymbolicLink()) throw new Error('Symbolic links are blocked in the local workspace.');
      if (index < segments.length - 1 && !stat.isDirectory()) throw new Error('A parent path is not a folder.');
      if (index === segments.length - 1 && !stat.isFile()) throw new Error('Choose a regular text file.');
    }

    const candidate = this.path.resolve(root, ...segments);
    const parent = this.path.dirname(candidate);
    const realParent = this.fs.realpathSync(parent);
    if (!pathIsWithin(root, realParent, this.path)) throw new Error('The file path resolves outside the selected project folder.');
    if (!allowMissing || this.fs.existsSync(candidate)) {
      const realTarget = this.fs.realpathSync(candidate);
      if (!pathIsWithin(root, realTarget, this.path)) throw new Error('The file path resolves outside the selected project folder.');
    }
    return { absolutePath: candidate, relativePath: normalized };
  }

  _readText(absolutePath) {
    const constants = this.fs.constants || fs.constants;
    const noFollowFlags = this.platform === 'win32' ? 0 : (constants.O_NOFOLLOW || 0) | (constants.O_NONBLOCK || 0);
    const flags = constants.O_RDONLY | noFollowFlags;
    let descriptor;
    try {
      descriptor = this.fs.openSync(absolutePath, flags);
      const stat = this.fs.fstatSync(descriptor);
      if (!stat.isFile() || stat.size > MAX_FILE_BYTES) throw new Error('Only text files up to 1 MB can be opened.');
      const bytes = Buffer.allocUnsafe(MAX_FILE_BYTES + 1);
      let size = 0;
      while (size < bytes.length) {
        const count = this.fs.readSync(descriptor, bytes, size, bytes.length - size, size);
        if (count === 0) break;
        size += count;
      }
      if (size > MAX_FILE_BYTES) throw new Error('Only text files up to 1 MB can be opened.');
      const contentBytes = bytes.subarray(0, size);
      if (contentBytes.includes(0)) throw new Error('Binary files cannot be opened in the local workspace.');
      let content;
      try {
        content = new TextDecoder('utf-8', { fatal: true }).decode(contentBytes);
      } catch {
        throw new Error('This file is not valid UTF-8 text and cannot be opened safely.');
      }
      const sensitiveMatches = findSensitiveContent(content);
      if (sensitiveMatches.length) throw new SensitiveFileContentError(sensitiveMatches);
      return { content, hash: hashBytes(contentBytes), sizeBytes: size, bytes: Buffer.from(contentBytes) };
    } catch (error) {
      if (error instanceof SensitiveFileContentError
          || error.message && (error.message.startsWith('Only text files')
          || error.message.startsWith('Binary files')
          || error.message.startsWith('This file is not valid UTF-8'))) throw error;
      throw new Error('That file could not be opened safely; it may have changed or become a symbolic link.');
    } finally {
      if (descriptor !== undefined) {
        try { this.fs.closeSync(descriptor); } catch {}
      }
    }
  }

  listFiles() {
    const root = this._requireRoot();
    const results = [];
    let visitedEntries = 0;
    const visit = (directory, relativeDirectory, depth) => {
      if (depth > MAX_DEPTH || results.length >= MAX_FILES || visitedEntries >= MAX_VISITED_ENTRIES) return;
      try {
        const stat = this.fs.lstatSync(directory);
        const realDirectory = this.fs.realpathSync(directory);
        if (stat.isSymbolicLink() || !stat.isDirectory() || !pathIsWithin(root, realDirectory, this.path)) return;
      } catch {
        return;
      }
      let handle;
      try {
        handle = this.fs.opendirSync(directory);
      } catch {
        return;
      }
      const entries = [];
      try {
        while (visitedEntries < MAX_VISITED_ENTRIES) {
          const entry = handle.readSync();
          if (!entry) break;
          visitedEntries += 1;
          entries.push(entry);
        }
      } catch {
        return;
      } finally {
        try { handle.closeSync(); } catch {}
      }
      entries.sort((a, b) => a.name.localeCompare(b.name));
      for (const entry of entries) {
        if (results.length >= MAX_FILES || entry.name.startsWith('.cnnbuddy-tmp-')) continue;
        const relative = relativeDirectory ? `${relativeDirectory}/${entry.name}` : entry.name;
        let blocked;
        try { blocked = isBlockedRelativePath(relative); } catch { continue; }
        if (blocked || entry.isSymbolicLink()) continue;
        const absolute = this.path.join(directory, entry.name);
        let stat;
        try {
          stat = this.fs.lstatSync(absolute);
        } catch {
          continue;
        }
        if (stat.isSymbolicLink()) continue;
        if (entry.isDirectory()) {
          if (!SKIPPED_DIRS.has(entry.name.toLowerCase())) visit(absolute, relative, depth + 1);
          continue;
        }
        if (!entry.isFile() || !isTextFileName(relative) || stat.size > MAX_FILE_BYTES) continue;
        results.push({ path: relative, sizeBytes: stat.size });
      }
    };
    visit(root, '', 0);
    return results;
  }

  resolveDirectory(relativePath = '.') {
    const root = this._requireRoot();
    if (relativePath === '' || relativePath === '.') return { path: '.', absolutePath: root };
    const normalized = normalizeRelativePath(relativePath);
    const segments = normalized.split('/');
    let cursor = root;
    for (const segment of segments) {
      cursor = this.path.join(cursor, segment);
      if (!pathIsWithin(root, cursor, this.path)) throw new Error('The working directory must stay inside the selected project folder.');
      let stat;
      try { stat = this.fs.lstatSync(cursor); } catch {
        throw new Error('The command working directory no longer exists inside the selected project folder.');
      }
      if (stat.isSymbolicLink()) throw new Error('Symbolic links are blocked in command working directories.');
      if (!stat.isDirectory()) throw new Error('The command working directory must be a folder.');
    }
    const realDirectory = this.fs.realpathSync(cursor);
    if (!pathIsWithin(root, realDirectory, this.path)) throw new Error('The command working directory resolves outside the selected project folder.');
    return { path: normalized, absolutePath: cursor };
  }

  readFile(relativePath) {
    const { absolutePath, relativePath: safePath } = this._resolve(relativePath);
    const file = this._readText(absolutePath);
    return { path: safePath, content: file.content, hash: file.hash, sizeBytes: file.sizeBytes };
  }

  async applyFileChange({ relativePath, content, expectedHash } = {}, confirm = async () => false) {
    if (typeof content !== 'string' || content.includes('\0')
        || Buffer.byteLength(content, 'utf8') > MAX_FILE_BYTES
        || Buffer.from(content, 'utf8').toString('utf8') !== content) {
      throw new Error('A proposed file change must be valid UTF-8 text with no NUL bytes and no larger than 1 MB.');
    }
    const sensitiveMatches = findSensitiveContent(content);
    if (sensitiveMatches.length) throw new SensitiveFileContentError(sensitiveMatches);
    if (typeof expectedHash !== 'string' || !HEX_SHA256.test(expectedHash)) {
      throw new Error('The original file version is missing; reopen the file and review the change again.');
    }
    const target = this._resolve(relativePath);
    const initial = this._readText(target.absolutePath);
    if (initial.hash !== expectedHash.toLowerCase()) throw new Error('This file changed since you opened it. Reopen it and review the latest version.');
    if (initial.content === content) return { changed: false, reason: 'unchanged' };

    const approved = await confirm({
      path: target.relativePath,
      folderName: this.path.basename(this.root),
      originalHash: initial.hash,
      proposedHash: hashBytes(Buffer.from(content, 'utf8')),
    });
    if (!approved) return { changed: false, cancelled: true };

    const latest = this._readText(this._resolve(target.relativePath).absolutePath);
    if (latest.hash !== expectedHash.toLowerCase()) throw new Error('This file changed while you were reviewing it. Nothing was written; reopen it and review again.');

    const appliedHash = hashBytes(Buffer.from(content, 'utf8'));
    const id = crypto.randomUUID();
    const record = {
      id,
      relativePath: target.relativePath,
      originalBytes: latest.bytes.toString('base64'),
      originalHash: latest.hash,
      appliedHash,
      createdAt: new Date().toISOString(),
    };
    const recordPath = this.path.join(this.backupDir, `${id}.json`);
    this._atomicWrite(recordPath, this._encodeBackupRecord(record), 0o600);
    try {
      const resolved = this._resolve(target.relativePath);
      const current = this._readText(resolved.absolutePath);
      if (current.hash !== expectedHash.toLowerCase()) throw new Error('This file changed just before the write. Nothing was written; review it again.');
      this._atomicWrite(resolved.absolutePath, content, this.fs.statSync(resolved.absolutePath).mode & 0o777);
    } catch (error) {
      try { this.fs.unlinkSync(recordPath); } catch {}
      throw error;
    }
    this.records.set(id, record);
    this._pruneRecords();
    return { changed: true, path: target.relativePath, hash: appliedHash, undoId: id };
  }

  async undoFileChange(undoId, confirm = async () => false) {
    this._requireRoot();
    if (typeof undoId !== 'string' || !UUID.test(undoId)) throw new Error('That undo entry is not valid.');
    const record = this.records.get(undoId);
    if (!record) throw new Error('That change is no longer available to undo in this workspace.');
    const target = this._resolve(record.relativePath);
    const current = this._readText(target.absolutePath);
    if (current.hash !== record.appliedHash) throw new Error('This file changed after the approved edit. Undo is paused so newer work is not overwritten.');

    const approved = await confirm({ path: record.relativePath, folderName: this.path.basename(this.root), undo: true });
    if (!approved) return { changed: false, cancelled: true };

    const stillCurrent = this._readText(this._resolve(record.relativePath).absolutePath);
    if (stillCurrent.hash !== record.appliedHash) throw new Error('This file changed while undo was awaiting approval. Nothing was restored.');
    const originalBytes = this._decodeOriginalBytes(record);
    if (!originalBytes) throw new Error('The saved local backup is invalid; no file was restored.');
    this._atomicWrite(target.absolutePath, originalBytes, this.fs.statSync(target.absolutePath).mode & 0o777);
    this.fs.unlinkSync(this.path.join(this.backupDir, `${undoId}.json`));
    this.records.delete(undoId);
    return { changed: true, path: record.relativePath };
  }

  listUndoHistory() {
    return [...this.records.values()]
      .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
      .map(({ id, relativePath, createdAt }) => ({ id, path: relativePath, createdAt }));
  }

  _decodeOriginalBytes(record) {
    let bytes;
    if (typeof record.originalBytes === 'string') {
      if (record.originalBytes.length > MAX_ORIGINAL_BASE64_LENGTH
          || !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(record.originalBytes)) return null;
      bytes = Buffer.from(record.originalBytes, 'base64');
      if (bytes.toString('base64') !== record.originalBytes) return null;
    } else if (typeof record.originalContent === 'string'
        && Buffer.byteLength(record.originalContent, 'utf8') <= MAX_FILE_BYTES) {
      // Accept backups created by the first workspace build, then normalize
      // them in memory; the byte-based format also preserves a UTF-8 BOM.
      bytes = Buffer.from(record.originalContent, 'utf8');
    } else {
      return null;
    }
    if (bytes.length > MAX_FILE_BYTES || hashBytes(bytes) !== record.originalHash || bytes.includes(0)) return null;
    try {
      new TextDecoder('utf-8', { fatal: true }).decode(bytes);
    } catch {
      return null;
    }
    return bytes;
  }

  _encodeBackupRecord(record) {
    let encrypted;
    try { encrypted = this.encryptBackup(JSON.stringify(record)); } catch {
      throw new Error('Secure local backup encryption failed; no file change was applied.');
    }
    if (!Buffer.isBuffer(encrypted) || encrypted.length === 0) {
      throw new Error('Secure local backup encryption failed; no file change was applied.');
    }
    return Buffer.concat([BACKUP_MAGIC, encrypted]);
  }

  _decodeBackupRecord(bytes) {
    if (!Buffer.isBuffer(bytes)) throw new Error('The saved backup record is invalid.');
    if (bytes.subarray(0, BACKUP_MAGIC.length).equals(BACKUP_MAGIC)) {
      const plaintext = this.decryptBackup(bytes.subarray(BACKUP_MAGIC.length));
      if (typeof plaintext !== 'string') throw new Error('The saved backup could not be decrypted.');
      return { record: JSON.parse(plaintext), legacy: false };
    }
    // Migrate earlier plaintext records only when OS-backed encryption is
    // available. They are rewritten atomically after full validation.
    return { record: JSON.parse(bytes.toString('utf8')), legacy: true };
  }

  _loadRecords() {
    this.records.clear();
    let names = [];
    try { names = this.fs.readdirSync(this.backupDir).filter((name) => UUID.test(name.slice(0, -5)) && name.endsWith('.json')); } catch {}
    for (const name of names) {
      try {
        const absolute = this.path.join(this.backupDir, name);
        const stat = this.fs.lstatSync(absolute);
        if (stat.isSymbolicLink() || !stat.isFile() || stat.size > MAX_BACKUP_RECORD_BYTES) continue;
        if (this.platform !== 'win32') this.fs.chmodSync(absolute, 0o600);
        const decoded = this._decodeBackupRecord(this.fs.readFileSync(absolute));
        const record = decoded.record;
        const legacy = decoded.legacy;
        if (!record || record.id !== name.slice(0, -5) || !UUID.test(record.id)
            || !HEX_SHA256.test(record.originalHash) || !HEX_SHA256.test(record.appliedHash)
            || typeof record.createdAt !== 'string') continue;
        const originalBytes = this._decodeOriginalBytes(record);
        if (!originalBytes) continue;
        const safeTarget = this._resolve(record.relativePath);
        const current = this._readText(safeTarget.absolutePath);
        if (current.hash === record.originalHash) {
          // The process stopped after making the backup but before changing the file.
          this.fs.unlinkSync(absolute);
          continue;
        }
        const normalizedRecord = { ...record, originalBytes: originalBytes.toString('base64') };
        delete normalizedRecord.originalContent;
        if (legacy) this._atomicWrite(absolute, this._encodeBackupRecord(normalizedRecord), 0o600);
        // Keep backups even if a later edit changed the file; undo will refuse to
        // overwrite that newer work after its own hash check.
        this.records.set(record.id, normalizedRecord);
      } catch {
        // Invalid, stale, or path-unsafe backup records are ignored, never applied.
      }
    }
    this._pruneRecords();
  }

  _pruneRecords() {
    const newest = [...this.records.values()].sort((a, b) => b.createdAt.localeCompare(a.createdAt));
    for (const record of newest.slice(MAX_UNDO_RECORDS)) {
      try { this.fs.unlinkSync(this.path.join(this.backupDir, `${record.id}.json`)); } catch {}
      this.records.delete(record.id);
    }
  }

  _atomicWrite(target, content, mode = 0o600) {
    const temporary = this.path.join(this.path.dirname(target), `.cnnbuddy-tmp-${crypto.randomUUID()}`);
    let descriptor;
    try {
      descriptor = this.fs.openSync(temporary, 'wx', mode);
      this.fs.writeFileSync(descriptor, content);
      this.fs.fsyncSync(descriptor);
      this.fs.closeSync(descriptor);
      descriptor = undefined;
      this.fs.renameSync(temporary, target);
    } catch (error) {
      if (descriptor !== undefined) {
        try { this.fs.closeSync(descriptor); } catch {}
      }
      try { this.fs.unlinkSync(temporary); } catch {}
      throw new Error(`Could not safely write that file: ${error.message}`);
    }
  }
}

module.exports = {
  LocalWorkspace,
  MAX_FILE_BYTES,
  assertWorkspaceRootAllowed,
  isBlockedRelativePath,
  isTextFileName,
  normalizeRelativePath,
  pathIsWithin,
};
