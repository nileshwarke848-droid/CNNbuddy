import { useEffect, useMemo, useState } from 'react'
import './workspace.css'

type DiffLine = { kind: 'context' | 'remove' | 'add'; text: string }

function createDiff(before: string, after: string): { lines: DiffLine[]; compact: boolean } {
  const oldLines = before.split('\n')
  const newLines = after.split('\n')
  if (oldLines.length * newLines.length > 1_200_000) {
    return { lines: [], compact: true }
  }

  const rows = oldLines.length + 1
  const columns = newLines.length + 1
  const lcs = Array.from({ length: rows }, () => new Uint32Array(columns))
  for (let oldIndex = oldLines.length - 1; oldIndex >= 0; oldIndex -= 1) {
    for (let newIndex = newLines.length - 1; newIndex >= 0; newIndex -= 1) {
      lcs[oldIndex][newIndex] = oldLines[oldIndex] === newLines[newIndex]
        ? lcs[oldIndex + 1][newIndex + 1] + 1
        : Math.max(lcs[oldIndex + 1][newIndex], lcs[oldIndex][newIndex + 1])
    }
  }

  const lines: DiffLine[] = []
  let oldIndex = 0
  let newIndex = 0
  while (oldIndex < oldLines.length && newIndex < newLines.length) {
    if (oldLines[oldIndex] === newLines[newIndex]) {
      lines.push({ kind: 'context', text: oldLines[oldIndex] })
      oldIndex += 1
      newIndex += 1
    } else if (lcs[oldIndex + 1][newIndex] >= lcs[oldIndex][newIndex + 1]) {
      lines.push({ kind: 'remove', text: oldLines[oldIndex] })
      oldIndex += 1
    } else {
      lines.push({ kind: 'add', text: newLines[newIndex] })
      newIndex += 1
    }
  }
  while (oldIndex < oldLines.length) lines.push({ kind: 'remove', text: oldLines[oldIndex++] })
  while (newIndex < newLines.length) lines.push({ kind: 'add', text: newLines[newIndex++] })
  return { lines, compact: false }
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

interface Props {
  onBack: () => void
}

export default function CodingWorkspace({ onBack }: Props) {
  const api = window.cnnbuddyDesktop?.workspace
  const desktopAvailable = Boolean(api)
  useEffect(() => {
    if (!api) return undefined
    return () => {
      // Leaving or reloading the view revokes its folder grant and stops any
      // command whose controls would otherwise disappear with this component.
      void api.cancelCommand().catch(() => undefined)
      void api.closeFolder().catch(() => undefined)
    }
  }, [api])
  const [folder, setFolder] = useState<CnnbuddyWorkspaceFolder | null>(null)
  const [files, setFiles] = useState<CnnbuddyWorkspaceFile[]>([])
  const [activePath, setActivePath] = useState('')
  const [baseContent, setBaseContent] = useState('')
  const [draft, setDraft] = useState('')
  const [baseHash, setBaseHash] = useState('')
  const [undoHistory, setUndoHistory] = useState<CnnbuddyWorkspaceUndoEntry[]>([])
  const [filter, setFilter] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [commandExecutable, setCommandExecutable] = useState('')
  const [commandArgs, setCommandArgs] = useState<string[]>([])
  const [commandWorkingDirectory, setCommandWorkingDirectory] = useState('.')
  const [commandOutput, setCommandOutput] = useState('')
  const [commandStatus, setCommandStatus] = useState('')

  const changed = Boolean(activePath) && draft !== baseContent
  const review = useMemo(() => changed ? createDiff(baseContent, draft) : null, [baseContent, changed, draft])
  const visibleFiles = useMemo(() => {
    const query = filter.trim().toLowerCase()
    return query ? files.filter((item) => item.path.toLowerCase().includes(query)) : files
  }, [files, filter])

  const openFolder = async () => {
    if (!api || busy) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const selected = await api.chooseFolder()
      if (!selected) return
      setFolder(selected)
      setFiles(selected.files)
      setUndoHistory(selected.undoHistory)
      setActivePath('')
      setBaseContent('')
      setDraft('')
      setBaseHash('')
      setNotice(`Opened “${selected.name}”. No files have been sent to an AI provider.`)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not open that project folder.')
    } finally {
      setBusy(false)
    }
  }

  const closeFolder = async () => {
    if (!api || busy) return
    setBusy(true)
    setError('')
    try {
      await api.closeFolder()
      setFolder(null)
      setFiles([])
      setUndoHistory([])
      setActivePath('')
      setBaseContent('')
      setDraft('')
      setBaseHash('')
      setNotice('Project folder closed. CNNbuddy can no longer read or change it.')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not close the project folder.')
    } finally {
      setBusy(false)
    }
  }

  const openFile = async (relativePath: string) => {
    if (!api || busy) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const file = await api.readFile(relativePath)
      setActivePath(file.path)
      setBaseContent(file.content)
      setDraft(file.content)
      setBaseHash(file.hash)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not open that project file.')
    } finally {
      setBusy(false)
    }
  }

  const refreshWorkspace = async () => {
    if (!api || !folder) return
    const [nextFiles, nextHistory] = await Promise.all([api.listFiles(), api.listUndoHistory()])
    setFiles(nextFiles)
    setUndoHistory(nextHistory)
  }

  const applyChange = async () => {
    if (!api || !activePath || !baseHash || !changed || busy) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const result = await api.applyFileChange({
        relativePath: activePath,
        content: draft,
        expectedHash: baseHash,
      })
      if (result.cancelled) {
        setNotice('Change cancelled. The project file was not written.')
        return
      }
      if (!result.changed) {
        setNotice('The proposed text matches the current file; nothing was written.')
        return
      }
      const updated = await api.readFile(activePath)
      setBaseContent(updated.content)
      setDraft(updated.content)
      setBaseHash(updated.hash)
      await refreshWorkspace()
      setNotice(`Saved ${activePath}. The original is stored as an encrypted local restore point in CNNbuddy app data.`)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not apply that file change.')
    } finally {
      setBusy(false)
    }
  }

  const runCommand = async () => {
    if (!api || !folder || !commandExecutable.trim() || busy) return
    setBusy(true)
    setError('')
    setNotice('')
    setCommandOutput('')
    setCommandStatus('Waiting for native approval…')
    try {
      const result = await api.runCommand({
        executable: commandExecutable,
        args: commandArgs,
        workingDirectory: commandWorkingDirectory || '.',
      })
      if ('cancelled' in result) {
        setCommandStatus('Command cancelled before it started.')
        setNotice('Command cancelled. It was not started.')
        return
      }
      setCommandOutput(result.output)
      setCommandStatus(result.canceled
        ? 'Command stopped by your cancellation request.'
        : result.timedOut
          ? 'Command timed out and was stopped.'
          : result.error
            ? result.error
            : `Finished with exit code ${result.exitCode ?? 'unknown'}${result.signal ? ` (${result.signal})` : ''}${result.truncated ? ' · output truncated at 256 KB' : ''}.`)
      await refreshWorkspace()
      if (result.canceled) setNotice('The command was stopped. Its earlier file changes, if any, are not automatically undone.')
      else if (result.timedOut) setNotice('The command timed out. Any changes it made before stopping remain; review your project before continuing.')
      else setNotice('Command finished. CNNbuddy refreshed the file list; changes made by the command are not covered by workspace undo points.')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not run that command.')
      setCommandStatus('Command did not complete.')
    } finally {
      setBusy(false)
    }
  }

  const cancelCommand = async () => {
    if (!api) return
    try {
      const result = await api.cancelCommand()
      setCommandStatus(result.cancelled ? 'Stopping the command…' : 'No command is currently running.')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not cancel the command.')
    }
  }

  const undoChange = async (undoId: string) => {
    if (!api || busy) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const entry = undoHistory.find((item) => item.id === undoId)
      const result = await api.undoFileChange(undoId)
      if (result.cancelled) {
        setNotice('Undo cancelled. The project file was not changed.')
        return
      }
      await refreshWorkspace()
      if (activePath && entry?.path === activePath) {
        const restored = await api.readFile(activePath)
        setBaseContent(restored.content)
        setDraft(restored.content)
        setBaseHash(restored.hash)
      }
      setNotice(`Restored the saved original version of ${entry?.path ?? 'the project file'}.`)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not undo that file change.')
    } finally {
      setBusy(false)
    }
  }

  if (!desktopAvailable) {
    return (
      <div className="view-scroll mode-select-page">
        <section className="mode-select-hero workspace-hero">
          <button className="mode-back" onClick={onBack}>← Back to LLMs &amp; Agents</button>
          <span className="mode-kicker">Local coding workspace</span>
          <h1>This tool belongs in the desktop app</h1>
          <p>A browser tab cannot safely write to your project folder. Install and open CNNbuddy Desktop to use its native folder chooser and review-first file boundary.</p>
        </section>
        <aside className="mode-note workspace-warning"><strong>No folder access in browser mode.</strong><p>Your files have not been read or uploaded.</p></aside>
      </div>
    )
  }

  return (
    <div className="view-scroll mode-select-page workspace-page">
      <section className="mode-select-hero workspace-hero">
        <button className="mode-back" onClick={onBack}>← Back to LLMs &amp; Agents</button>
        <span className="mode-kicker">Stage 2 · Local workspace foundation</span>
        <h1>Work inside one project folder</h1>
        <p>Review every file diff and separately approve every exact command in a native desktop prompt. Project files are not sent to a model. Commands run as your current account and are <strong>not confined</strong> to this folder.</p>
        <div className="workspace-safety-strip">
          <span>🔒 One selected folder</span><span>🧾 Diff before writes</span><span>↩ Encrypted local undo points</span><span>✓ Exact argv + per-run approval</span>
        </div>
      </section>

      <section className="workspace-shell" aria-label="Local coding workspace">
        <div className="workspace-toolbar">
          <div className="workspace-root-label">
            <strong>{folder ? folder.name : 'No project folder selected'}</strong>
            {folder && <small title={folder.path}>{folder.path}</small>}
          </div>
          <div className="workspace-toolbar-actions">
            <button type="button" className="home-cta primary" onClick={() => void openFolder()} disabled={busy}>
              {folder ? 'Choose a different folder' : 'Choose project folder'}
            </button>
            {folder && <button type="button" className="workspace-secondary" onClick={() => void closeFolder()} disabled={busy}>Close folder</button>}
          </div>
        </div>

        {error && <div className="workspace-alert error" role="alert">{error}</div>}
        {notice && <div className="workspace-alert" role="status">{notice}</div>}

        {!folder ? (
          <div className="workspace-empty"><span aria-hidden="true">📁</span><strong>Choose one project folder to begin</strong><p>Protected system locations, common secret names/extensions, and symbolic links are blocked by default. Likely credentials detected in file contents are also blocked, using heuristic local patterns only; this cannot find every secret. The folder grant is cleared when you close this view, close the folder, or restart the app.</p></div>
        ) : (
          <div className="workspace-columns">
            <aside className="workspace-files">
              <div className="workspace-panel-title"><strong>Project files</strong><span>{files.length}{files.length >= 600 ? '+' : ''}</span></div>
              <input aria-label="Filter project files" className="workspace-search" value={filter} onChange={(event) => setFilter(event.target.value)} placeholder="Filter files…" />
              <div className="workspace-file-list">
                {visibleFiles.map((file) => (
                  <button type="button" key={file.path} className={`workspace-file ${activePath === file.path ? 'active' : ''}`} onClick={() => void openFile(file.path)} disabled={busy}>
                    <span>{file.path}</span><small>{formatBytes(file.sizeBytes)}</small>
                  </button>
                ))}
                {visibleFiles.length === 0 && <p className="workspace-empty-small">No safe text files match.</p>}
              </div>
              <div className="workspace-undo-list">
                <div className="workspace-panel-title"><strong>Saved undo points</strong><span>{undoHistory.length}</span></div>
                {undoHistory.length === 0
                  ? <p className="workspace-empty-small">Approved edits create local restore points.</p>
                  : undoHistory.map((entry) => <div className="workspace-undo-row" key={entry.id}>
                    <span title={entry.path}>{entry.path}</span>
                    <button type="button" onClick={() => void undoChange(entry.id)} disabled={busy}>Undo</button>
                  </div>)}
              </div>
            </aside>

            <main className="workspace-editor">
              {!activePath ? (
                <div className="workspace-empty editor-empty"><span aria-hidden="true">📝</span><strong>Choose a file to review</strong><p>Only recognized UTF-8 text and code files up to 1 MB are shown.</p></div>
              ) : (
                <>
                  <div className="workspace-panel-title workspace-editor-title"><strong>{activePath}</strong><span>{changed ? 'Draft not saved' : 'Current file'}</span></div>
                  <label className="workspace-editor-label" htmlFor="workspace-draft">Proposed file contents</label>
                  <textarea id="workspace-draft" className="workspace-textarea" spellCheck={false} value={draft} onChange={(event) => setDraft(event.target.value)} disabled={busy} />
                  {changed && review && (
                    <section className="workspace-diff" aria-label="Review proposed diff">
                      <div className="workspace-diff-header"><strong>Review this change</strong><span>{review.compact ? 'Large change · compare full versions below' : `${review.lines.filter((line) => line.kind === 'remove').length} removed · ${review.lines.filter((line) => line.kind === 'add').length} added`}</span></div>
                      {review.compact ? <p className="workspace-empty-small">This file is too large for an inline line-by-line diff. Compare the complete before and proposed versions below before approving.</p> : (
                        <pre className="workspace-diff-code">{review.lines.slice(0, 600).map((line, index) => <span className={`diff-${line.kind}`} key={`${index}-${line.kind}`}>{line.kind === 'remove' ? '-' : line.kind === 'add' ? '+' : ' '}{line.text}{'\n'}</span>)}{review.lines.length > 600 && <span className="diff-context">… diff display truncated; full before/after remains available below {'\n'}</span>}</pre>
                      )}
                      <details className="workspace-full-compare">
                        <summary>Compare full before and proposed text</summary>
                        <div className="workspace-compare-columns">
                          <pre><strong>Before</strong>{'\n'}{baseContent}</pre>
                          <pre><strong>Proposed</strong>{'\n'}{draft}</pre>
                        </div>
                      </details>
                      <p className="workspace-approval-note">Clicking “Review diff and approve write” opens a separate desktop confirmation. Nothing is written if you cancel.</p>
                    </section>
                  )}
                  <div className="workspace-editor-actions">
                    <button type="button" className="workspace-secondary" onClick={() => setDraft(baseContent)} disabled={!changed || busy}>Discard draft</button>
                    <button type="button" className="home-cta primary" onClick={() => void applyChange()} disabled={!changed || busy}>
                      {busy ? 'Waiting…' : 'Review diff and approve write'}
                    </button>
                  </div>
                </>
              )}
            </main>
            <section className="workspace-command-panel" aria-label="Approved command runner">
              <div className="workspace-panel-title"><strong>Run one exact command</strong><span>Native approval required for each run</span></div>
              <p>Enter an executable and separate argument values. CNNbuddy does not join them into a shell command string. The command runs as your current user, with no elevation requested, from the selected project (or a subfolder).</p>
              <div className="workspace-command-fields">
                <label>Executable name or absolute path<input value={commandExecutable} onChange={(event) => setCommandExecutable(event.target.value)} placeholder="e.g. python, node, git" disabled={busy} /></label>
                <label>Working folder inside this project<input value={commandWorkingDirectory} onChange={(event) => setCommandWorkingDirectory(event.target.value)} placeholder="." disabled={busy} /></label>
              </div>
              <div className="workspace-command-args">
                <strong>Arguments (one value per box)</strong>
                {commandArgs.map((argument, index) => <div className="workspace-command-arg" key={index}>
                  <input aria-label={`Command argument ${index + 1}`} value={argument} onChange={(event) => setCommandArgs((current) => current.map((value, item) => item === index ? event.target.value : value))} disabled={busy} />
                  <button type="button" className="workspace-secondary" onClick={() => setCommandArgs((current) => current.filter((_value, item) => item !== index))} disabled={busy}>Remove</button>
                </div>)}
                <button type="button" className="workspace-secondary" onClick={() => setCommandArgs((current) => [...current, ''])} disabled={busy || commandArgs.length >= 64}>+ Add argument</button>
              </div>
              <div className="workspace-command-actions">
                <button type="button" className="home-cta primary" onClick={() => void runCommand()} disabled={busy || !folder || !commandExecutable.trim()}>{busy ? 'Running / awaiting approval…' : 'Review and approve command'}</button>
                {busy && <button type="button" className="workspace-secondary" onClick={() => void cancelCommand()}>Stop command</button>}
                {commandStatus && <span role="status">{commandStatus}</span>}
              </div>
              {commandOutput && <pre className="workspace-command-output" aria-label="Command output">{commandOutput}</pre>}
              <div className="workspace-command-warning"><strong>Important boundary:</strong> this is not a project sandbox. An approved program can access files outside the selected folder, use the network, and start other programs. The 2-minute timeout and 256 KB output cap limit runtime/output, not what the program can do before stopping. Command changes are not included in encrypted undo points. Do not approve commands you do not understand.</div>
            </section>
          </div>
        )}
      </section>

      <aside className="mode-note workspace-warning"><strong>Model access stays off.</strong><p>Project files are not sent to an AI model, and no model can run a command. Leaving this screen closes the folder grant and discards any unsaved draft; undo backups use secure OS storage. The credential scanner is local and heuristic: it can miss secrets, so do not treat it as complete protection.</p></aside>
    </div>
  )
}
