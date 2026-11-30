import { useCallback, useEffect, useMemo, useState } from 'react'
import { LayerNode, TrainSettings } from '../lib/types'

const API = '/api/local-vault'
type BackupProject = { projectName: string; layers: LayerNode[]; settings: TrainSettings }
type VaultStatus = { initialized: boolean; unlocked: boolean; vaultFile: string }
type ProjectSummary = { id: string; projectName: string; createdAt: string; updatedAt: string }

type Props = {
  backendOnline: boolean
  currentProject: BackupProject
  sessionToken: string | null
  username: string | null
  onSessionChange: (token: string | null, username: string | null) => void
  onLoadProject: (project: BackupProject) => void
  onNotify: (message: string) => void
}

async function responseJson(response: Response) {
  const body = await response.json().catch(() => ({}))
  if (!response.ok) {
    const error: any = new Error(String(body?.detail ?? `Request failed (${response.status})`))
    error.status = response.status
    throw error
  }
  return body
}

export default function LocalVault({ backendOnline, currentProject, sessionToken, username, onSessionChange, onLoadProject, onNotify }: Props) {
  const [status, setStatus] = useState<VaultStatus | null>(null)
  const [projects, setProjects] = useState<ProjectSummary[]>([])
  const [selectedId, setSelectedId] = useState('')
  const [profileName, setProfileName] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const authorizedHeaders = useMemo<Record<string, string>>(() => {
    const headers: Record<string, string> = {}
    if (sessionToken) headers['X-CNNbuddy-Vault-Session'] = sessionToken
    return headers
  }, [sessionToken])

  const refreshStatus = useCallback(async () => {
    if (!backendOnline) return
    try {
      const response = await fetch(`${API}/status`)
      const result = await responseJson(response)
      setStatus(result)
    } catch (err: any) {
      setError(err?.message ?? 'Could not check local vault status.')
    }
  }, [backendOnline])

  const refreshProjects = useCallback(async (token = sessionToken) => {
    if (!backendOnline || !token) return
    const response = await fetch(`${API}/projects`, { headers: { 'X-CNNbuddy-Vault-Session': token } })
    const result = await responseJson(response)
    setProjects(Array.isArray(result.projects) ? result.projects : [])
  }, [backendOnline, sessionToken])

  const reportError = (err: any, fallback: string) => {
    if (err?.status === 401) {
      onSessionChange(null, null)
      setProjects([])
    }
    setError(err?.message ?? fallback)
  }

  useEffect(() => { void refreshStatus() }, [refreshStatus])
  useEffect(() => {
    if (sessionToken) void refreshProjects(sessionToken).catch((err: any) => {
      setError(err?.message ?? 'Could not read local project backups.')
      onSessionChange(null, null)
    })
    else setProjects([])
  }, [sessionToken, refreshProjects, onSessionChange])

  const authenticate = async (mode: 'setup' | 'unlock') => {
    setError('')
    if (mode === 'setup' && password !== confirmPassword) {
      setError('The two passwords do not match.')
      return
    }
    setBusy(true)
    try {
      const response = await fetch(`${API}/${mode}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(mode === 'setup' ? { username: profileName, password } : { password }),
      })
      const result = await responseJson(response)
      onSessionChange(result.sessionToken, result.username)
      setPassword('')
      setConfirmPassword('')
      await refreshProjects(result.sessionToken)
      await refreshStatus()
      onNotify(mode === 'setup' ? 'Local encrypted vault created on this computer.' : 'Local vault unlocked.')
    } catch (err: any) {
      setError(err?.message ?? 'Could not open the local vault.')
    } finally {
      setBusy(false)
    }
  }

  const lock = async () => {
    if (!sessionToken) return
    setBusy(true)
    try {
      const response = await fetch(`${API}/lock`, { method: 'POST', headers: authorizedHeaders })
      await responseJson(response)
      onSessionChange(null, null)
      setStatus((current) => current ? { ...current, unlocked: false } : current)
      onNotify('Local vault locked.')
    } catch (err: any) {
      reportError(err, 'Could not lock the vault.')
    } finally {
      setBusy(false)
    }
  }

  const saveCurrent = async (asNew = false) => {
    if (!sessionToken) return
    setBusy(true)
    setError('')
    const id = !asNew && selectedId ? selectedId : `p_${crypto.randomUUID()}`
    try {
      const response = await fetch(`${API}/projects/${encodeURIComponent(id)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json', ...authorizedHeaders },
        body: JSON.stringify({ project: currentProject }),
      })
      await responseJson(response)
      setSelectedId(id)
      await refreshProjects(sessionToken)
      onNotify(`Saved “${currentProject.projectName}” to this computer’s encrypted vault.`)
    } catch (err: any) {
      reportError(err, 'Could not save this project.')
    } finally {
      setBusy(false)
    }
  }

  const loadBackup = async (id: string) => {
    if (!sessionToken) return
    setBusy(true)
    setError('')
    try {
      const response = await fetch(`${API}/projects/${encodeURIComponent(id)}`, { headers: authorizedHeaders })
      const result = await responseJson(response)
      onLoadProject(result.project)
      setSelectedId(id)
      onNotify(`Loaded “${result.project.projectName}” from this computer’s encrypted vault.`)
    } catch (err: any) {
      reportError(err, 'Could not load this project backup.')
    } finally {
      setBusy(false)
    }
  }

  const deleteBackup = async (id: string) => {
    if (!sessionToken || !window.confirm('Permanently delete this local project backup?')) return
    setBusy(true)
    setError('')
    try {
      const response = await fetch(`${API}/projects/${encodeURIComponent(id)}`, { method: 'DELETE', headers: authorizedHeaders })
      await responseJson(response)
      if (selectedId === id) setSelectedId('')
      await refreshProjects(sessionToken)
      onNotify('Deleted the local project backup.')
    } catch (err: any) {
      reportError(err, 'Could not delete this project backup.')
    } finally {
      setBusy(false)
    }
  }

  if (!backendOnline) {
    return <section className="local-vault-page"><div className="local-vault-card"><h2>🔐 Local encrypted vault</h2><p>The local Python backend is required. Start CNNbuddy to create or open your encrypted project vault.</p></div></section>
  }
  if (!status) {
    return <section className="local-vault-page"><div className="local-vault-card"><h2>🔐 Local encrypted vault</h2><p>{error || 'Checking for an existing encrypted vault on this PC…'}</p><button onClick={() => void refreshStatus()}>Check again</button></div></section>
  }

  return (
    <section className="local-vault-page">
      <div className="local-vault-card">
        <div className="local-vault-heading"><div><h2>🔐 Local encrypted vault</h2><p>Your PC is the account and database. There is no cloud service or remote server.</p></div>
          {sessionToken && <button onClick={lock} disabled={busy}>Lock vault</button>}
        </div>
        {error && <div className="local-vault-error" role="alert">{error}</div>}
        {!sessionToken ? (
          status?.initialized ? (
            <form className="local-vault-form" onSubmit={(event) => { event.preventDefault(); void authenticate('unlock') }}>
              <p>This computer already has a vault. Enter its passphrase to unlock it.</p>
              <label>Passphrase<input type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} minLength={12} required /></label>
              <button className="primary" disabled={busy}>{busy ? 'Unlocking…' : 'Unlock local vault'}</button>
            </form>
          ) : (
            <form className="local-vault-form" onSubmit={(event) => { event.preventDefault(); void authenticate('setup') }}>
              <p>Create a local profile. The passphrase encrypts the vault; it cannot be reset or recovered by CNNbuddy.</p>
              <label>Profile name<input value={profileName} onChange={(e) => setProfileName(e.target.value)} maxLength={64} required /></label>
              <label>Passphrase (12+ characters)<input type="password" autoComplete="new-password" value={password} onChange={(e) => setPassword(e.target.value)} minLength={12} required /></label>
              <label>Confirm passphrase<input type="password" autoComplete="new-password" value={confirmPassword} onChange={(e) => setConfirmPassword(e.target.value)} minLength={12} required /></label>
              <button className="primary" disabled={busy}>{busy ? 'Creating…' : 'Create local vault'}</button>
            </form>
          )
        ) : (
          <>
            <div className="local-vault-unlocked"><strong>Unlocked as {username || 'local user'}</strong><span>Unlock session expires after 15 minutes idle; the next action requires your passphrase again.</span></div>
            <div className="local-vault-save">
              <div><strong>Current project: {currentProject.projectName}</strong><small>Only this project’s canvas and training settings are saved. Datasets, model weights, API keys, and browser data are excluded.</small></div>
              <div className="local-vault-save-actions">
                <button className="primary" onClick={() => void saveCurrent()} disabled={busy}>{busy ? 'Saving…' : selectedId ? 'Update selected backup' : 'Save current project locally'}</button>
                {selectedId && <button onClick={() => void saveCurrent(true)} disabled={busy}>Save as a new backup</button>}
              </div>
            </div>
            <h3>Saved on this computer ({projects.length})</h3>
            {projects.length === 0 ? <p className="local-vault-empty">No local project backups yet.</p> : (
              <div className="local-vault-list">
                {projects.map((project) => <div className={`local-vault-item ${selectedId === project.id ? 'selected' : ''}`} key={project.id}>
                  <div><strong>{project.projectName}</strong><small>Updated {new Date(project.updatedAt).toLocaleString()}</small></div>
                  <div className="local-vault-item-actions"><button disabled={busy} onClick={() => void loadBackup(project.id)}>Load</button><button disabled={busy} onClick={() => { setSelectedId(project.id); onNotify('Selected backup. Saving the current project will replace this entry.') }}>Select</button><button className="danger" disabled={busy} onClick={() => void deleteBackup(project.id)}>Delete</button></div>
                </div>)}
              </div>
            )}
          </>
        )}
      </div>
      <p className="local-vault-footnote">Encrypted with a passphrase-derived key and AES-GCM before it is written to a hidden per-user app-data file. This is a local lock, not a separate operating-system account. Anyone with access to your unlocked computer can use CNNbuddy. Copy the encrypted vault file while locked for an offline backup; losing the file or passphrase means losing the saved projects. File location: <code>{status?.vaultFile || 'checking…'}</code></p>
    </section>
  )
}
