// Plain-language file-safety hints for LAN group sharing.
// CNNbuddy cannot scan files for viruses or malware, and it does not pretend to.
// These helpers only point out file kinds that can run programs on a computer, or
// that can contain any kind of file, so people open a shared file deliberately.

export type FileRiskLevel = 'runnable' | 'container' | 'ordinary'

export interface FileRisk {
  level: FileRiskLevel
  /** Short badge text; empty for ordinary files. */
  label: string
  /** Full sentence used in the confirmation dialog; empty for ordinary files. */
  warning: string
}

const RUNNABLE = new Set([
  'exe', 'msi', 'msix', 'bat', 'cmd', 'com', 'scr', 'ps1', 'psm1', 'vbs', 'vbe',
  'js', 'jse', 'wsf', 'wsh', 'msc', 'reg', 'dll', 'sys', 'hta', 'cpl', 'lnk',
  'jar', 'apk', 'app', 'pkg', 'deb', 'rpm', 'sh', 'bash',
])

const CONTAINER = new Set([
  'zip', 'rar', '7z', 'tar', 'gz', 'bz2', 'xz', 'cab', 'iso', 'img', 'vhd', 'vhdx', 'dmg',
])

/** Last filename extension, lowercased. Handles "photo.jpg.exe" and "backup.tar.gz". */
export function fileExtension(name: string): string {
  const base = String(name || '').trim()
  const dot = base.lastIndexOf('.')
  if (dot <= 0 || dot === base.length - 1) return ''
  return base.slice(dot + 1).toLowerCase()
}

export function fileRisk(name: string): FileRisk {
  const extension = fileExtension(name)
  if (!extension) return { level: 'ordinary', label: '', warning: '' }
  if (RUNNABLE.has(extension)) {
    return {
      level: 'runnable',
      label: 'Can run programs',
      warning: `A .${extension} file can run programs on the computer that opens it.`,
    }
  }
  if (CONTAINER.has(extension)) {
    return {
      level: 'container',
      label: 'May hold programs',
      warning: `A .${extension} file is a container: it can hold anything, including programs.`,
    }
  }
  return { level: 'ordinary', label: '', warning: '' }
}

/** Full warning sentence for a filename, or an empty string when nothing special applies. */
export function fileRiskWarning(name: string): string {
  return fileRisk(name).warning
}
