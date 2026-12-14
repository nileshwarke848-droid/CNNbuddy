import { useEffect, useState } from 'react'
import './sandbox-browser.css'

interface Props { onBack: () => void }

export default function SandboxBrowserWorkspace({ onBack }: Props) {
  const api = window.cnnbuddyDesktop?.browser
  const [url, setUrl] = useState('https://example.com/')
  const [status, setStatus] = useState<CnnbuddyBrowserStatus | null>(null)
  const [page, setPage] = useState<CnnbuddyBrowserPage | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  useEffect(() => {
    if (!api) return
    let active = true
    void api.status().then((value) => { if (active) setStatus(value) }).catch(() => undefined)
    return () => { active = false }
  }, [api])

  const run = async (action: () => Promise<unknown>, success: string, clearSnapshot = false) => {
    if (!api || busy) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const result = await action()
      setStatus(await api.status())
      const resultObject = result && typeof result === 'object' ? result as Record<string, unknown> : null
      if (resultObject?.navigationCancelled === true) {
        setNotice('Navigation cancelled. The existing page was not replaced.')
      } else {
        if (clearSnapshot && resultObject?.changed !== false) setPage(null)
        setNotice(success)
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The sandbox browser action did not complete.')
    } finally {
      setBusy(false)
    }
  }

  const inspect = async () => {
    if (!api || busy) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const snapshot = await api.inspect()
      setPage(snapshot)
      setStatus(await api.status())
      setNotice('Visible page text is shown locally only. It is untrusted website content and has not been sent to an AI provider.')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not inspect the sandbox browser page.')
    } finally {
      setBusy(false)
    }
  }

  if (!api) {
    return (
      <div className="view-scroll mode-select-page">
        <section className="mode-select-hero browser-hero">
          <button className="mode-back" onClick={onBack}>← Back to LLMs &amp; Agents</button>
          <span className="mode-kicker">Sandbox browser</span>
          <h1>This tool belongs in the desktop app</h1>
          <p>The browser sandbox uses an isolated Electron profile and native approval prompts. A regular browser tab cannot provide that boundary.</p>
        </section>
        <aside className="mode-note"><strong>No browser session was started.</strong><p>This web version has not received browser or file-system permissions.</p></aside>
      </div>
    )
  }

  return (
    <div className="view-scroll mode-select-page sandbox-browser-page">
      <section className="mode-select-hero browser-hero">
        <button className="mode-back" onClick={onBack}>← Back to LLMs &amp; Agents</button>
        <span className="mode-kicker">Stage 3 · Sandbox browser</span>
        <h1>Browse in a temporary profile</h1>
        <p>Open a separate Electron window with no normal-browser cookies or CNNbuddy preload. Only public HTTPS sites are allowed; local/private network targets, downloads, pop-ups, insecure HTTP and browser permissions are blocked. Each top-level navigation and write request asks first.</p>
        <div className="workspace-safety-strip"><span>🫥 Temporary profile</span><span>⛔ No Node / app bridge</span><span>🔐 HTTPS only</span><span>✅ Approval before navigation / POST</span></div>
      </section>

      <section className="sandbox-browser-shell" aria-label="Sandbox browser controls">
        <div className="sandbox-browser-address">
          <label htmlFor="sandbox-url">Public HTTPS address</label>
          <div className="sandbox-browser-address-row">
            <input id="sandbox-url" value={url} onChange={(event) => setUrl(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter') void run(() => api.open(url), 'The separate sandbox window is open. Approve the native navigation prompt to load a page.', true) }} disabled={busy} placeholder="https://example.com" />
            <button type="button" className="home-cta primary" disabled={busy || !url.trim()} onClick={() => void run(() => api.open(url), 'The separate sandbox window is open. Approve the native navigation prompt to load a page.', true)}>{busy ? 'Waiting…' : status?.active ? 'Navigate' : 'Open sandbox browser'}</button>
          </div>
          {status?.active && <small className="sandbox-current-url">Current page: {status.url}</small>}
        </div>

        <div className="sandbox-browser-actions">
          <button type="button" className="workspace-secondary" disabled={busy || !status?.active} onClick={() => void run(() => api.back(), 'Back navigation requested. The browser will ask before loading the prior page.', true)}>← Back</button>
          <button type="button" className="workspace-secondary" disabled={busy || !status?.active} onClick={() => void run(() => api.forward(), 'Forward navigation requested. The browser will ask before loading the next page.', true)}>Forward →</button>
          <button type="button" className="workspace-secondary" disabled={busy || !status?.active} onClick={() => void inspect()}>Read visible text locally</button>
          <button type="button" className="workspace-secondary danger" disabled={busy || !status?.active} onClick={() => void run(() => api.close(), 'Sandbox browser closed and its temporary storage was cleared.', true)}>Close browser and clear profile</button>
        </div>
        {error && <div className="workspace-alert error" role="alert">{error}</div>}
        {notice && <div className="workspace-alert" role="status">{notice}</div>}
        {page && <section className="sandbox-page-snapshot">
          <div><strong>{page.title || 'Untitled page'}</strong><small>{page.url}</small></div>
          <p>UNTRUSTED PAGE TEXT · local preview only · {page.text.length.toLocaleString()} characters (capped)</p>
          <pre>{page.text}</pre>
        </section>}
      </section>

      <aside className="mode-note workspace-warning"><strong>Important boundary</strong><p>A page cannot read normal browser cookies or CNNbuddy project files through this browser profile. A website can still read text you enter into its page and can send data to public websites you approve; do not enter private information unless you trust the site. Browser DNS checks reduce local-network access but cannot eliminate all DNS-rebinding or Chromium vulnerabilities. Page text is untrusted; sending it to a cloud chat provider requires a separate approval prompt.</p></aside>
    </div>
  )
}
