// Offline checks for the LAN group file-safety labels — runs without the backend (CI-friendly).
// CNNbuddy cannot scan file contents; these checks only verify the filename-based hints.
import { fileExtension, fileRisk, fileRiskWarning } from '../src/lib/fileSafety'

const assert = (cond: unknown, msg: string) => { if (!cond) throw new Error('ASSERT FAILED: ' + msg) }

// extension parsing
assert(fileExtension('report.pdf') === 'pdf', 'simple extension')
assert(fileExtension('photo.jpg.exe') === 'exe', 'double extension keeps the last part')
assert(fileExtension('backup.tar.gz') === 'gz', 'archive chain keeps the last part')
assert(fileExtension('README') === '', 'no extension')
assert(fileExtension('.bashrc') === '', 'leading-dot files have no extension')
assert(fileExtension('notes.') === '', 'trailing dot has no extension')
assert(fileExtension('  setup.EXE  ') === 'exe', 'trimmed and lowercased')

// risk levels
assert(fileRisk('setup.exe').level === 'runnable', 'exe is runnable')
assert(fileRisk('install.BAT').level === 'runnable', 'matching is case-insensitive')
assert(fileRisk('script.ps1').level === 'runnable', 'powershell script is runnable')
assert(fileRisk('photo.jpg.exe').level === 'runnable', 'a disguised executable is still caught')
assert(fileRisk('archive.zip').level === 'container', 'zip is a container')
assert(fileRisk('disk.iso').level === 'container', 'iso is a container')
assert(fileRisk('holiday-photo.jpg').level === 'ordinary', 'ordinary picture needs no warning')
assert(fileRisk('notes.pdf').level === 'ordinary', 'ordinary document needs no warning')
assert(fileRisk('model.weights').level === 'ordinary', 'unknown extension is treated as ordinary')

// wording used by the UI
assert(fileRiskWarning('setup.exe').includes('run programs'), 'runnable warning mentions running programs')
assert(fileRiskWarning('archive.zip').includes('container'), 'container warning mentions being a container')
assert(fileRiskWarning('holiday-photo.jpg') === '', 'ordinary files have no warning text')
assert(fileRisk('setup.exe').label !== '' && fileRisk('notes.pdf').label === '', 'badge text only for risky kinds')

console.log('file-safety checks: all passed')
