import { useCallback, useEffect, useState } from 'react'
import type { LayerNode, TrainSettings } from '../lib/types'

interface Guess { name: string; percent: number }
interface ResultRow { file: string; top: Guess[]; error?: string }
interface LabelCount { name: string; count: number }
interface Summary {
  total: number
  predicted: number
  unreadable: number
  averageConfidencePercent: number
  needsReview: number
  thresholdPercent: number
  perLabel: LabelCount[]
}
interface Job {
  id: string
  name: string
  created: number
  status: string
  images: number
  overLimit: number
  skippedNotImage: number
  skippedOversize: number
  bytes: number
  dataset: string
  thresholdPercent: number
  summary: Summary | null
  finished: number | null
  error?: string
  hasResults?: boolean
  hasSorted?: boolean
}
interface SortResult {
  copied: number
  needsReview: number
  missing: number
  folders: LabelCount[]
  outputFolder: string
  note: string
}

const API = '/api'

function formatBytes(bytes: number) {
  if (!bytes) return '0 B'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`
}

function confidenceTone(percent: number, threshold: number) {
  if (percent >= threshold) return 'ok'
  if (percent >= threshold - 20) return 'soft'
  return 'low'
}

export default function UseMyModel({ layers, settings, backendOnline, onNotify }: {
  layers: LayerNode[]
  settings: TrainSettings
  backendOnline: boolean
  onNotify: (message: string) => void
}) {
  const [jobs, setJobs] = useState<Job[]>([])
  const [activeId, setActiveId] = useState('')
  const [preview, setPreview] = useState<ResultRow[]>([])
  const [csvUrl, setCsvUrl] = useState('')
  const [limits, setLimits] = useState({ maxImagesPerJob: 5000, maxUploadBytes: 1073741824, maxStoredJobs: 5 })
  const [busy, setBusy] = useState(false)
  const [running, setRunning] = useState(false)
  const [progress, setProgress] = useState<{ done: number; total: number; current: string } | null>(null)
  const [logs, setLogs] = useState<string[]>([])
  const [notice, setNotice] = useState('')
  const [problem, setProblem] = useState('')
  const [threshold, setThreshold] = useState(70)
  const [batchSize, setBatchSize] = useState(16)
  const [cpuThreads, setCpuThreads] = useState(settings.cpuThreads ?? 2)
  const [sorted, setSorted] = useState<SortResult | null>(null)
  const [jobName, setJobName] = useState('')

  const activeJob = jobs.find((job) => job.id === activeId)
  const trainable = layers.some((layer) => !['start', 'end', 'note'].includes(layer.type))
  const dataset = settings.dataset || ''
  const isCsvDataset = dataset.toLowerCase().startsWith('csv:')

  const request = useCallback(async (url: string, init?: RequestInit) => {
    const response = await fetch(url, init)
    const data = await response.json().catch(() => ({}))
    if (!response.ok) throw new Error((data as { detail?: string }).detail || 'That action did not work. Please try again.')
    return data as Record<string, any>
  }, [])

  const loadJobs = useCallback(async (keepId?: string) => {
    const data = await request(`${API}/predict/jobs`)
    const list: Job[] = data.jobs || []
    if (data.limits) setLimits(data.limits)
    setJobs(list)
    setActiveId((current) => {
      const wanted = keepId ?? current
      return list.some((job) => job.id === wanted) ? wanted : list[0]?.id || ''
    })
  }, [request])

  const loadDetail = useCallback(async (id: string) => {
    if (!id) { setPreview([]); setCsvUrl(''); setSorted(null); return }
    const data = await request(`${API}/predict/jobs/${id}`)
    setPreview(data.preview || [])
    setCsvUrl(data.csvUrl || '')
    setSorted(data.job?.sorted || null)
    if (typeof data.job?.thresholdPercent === 'number') setThreshold(data.job.thresholdPercent)
  }, [request])

  useEffect(() => {
    loadJobs().catch((error) => setProblem(error instanceof Error ? error.message : 'Could not reach the local backend.'))
  }, [loadJobs])

  useEffect(() => {
    loadDetail(activeId).catch((error) => setProblem(error instanceof Error ? error.message : 'Could not load that job.'))
  }, [activeId, loadDetail])

  const addPictures = async (files: FileList | null) => {
    if (!files || files.length === 0) return
    setBusy(true); setNotice(''); setProblem('')
    try {
      const form = new FormData()
      for (const file of Array.from(files)) form.append('files', file)
      form.append('name', jobName.trim() || files[0].name.replace(/\.[^.]+$/, ''))
      const data = await request(`${API}/predict/jobs`, { method: 'POST', body: form })
      const job: Job = data.job
      await loadJobs(job.id)
      setJobName('')
      const skipped = (job.skippedNotImage || 0) + (job.skippedOversize || 0)
      setNotice(`${job.images.toLocaleString()} picture${job.images === 1 ? '' : 's'} added to “${job.name}” (${formatBytes(job.bytes)}).${skipped ? ` ${skipped} file${skipped === 1 ? '' : 's'} were skipped because they are not pictures or are too large.` : ''} They are stored only on this computer.`)
      onNotify('Pictures added — choose Run prediction when ready.')
    } catch (error) {
      setProblem(error instanceof Error ? error.message : 'Adding those pictures did not work.')
    } finally { setBusy(false) }
  }

  const runPrediction = async () => {
    if (!activeId) return
    setRunning(true); setLogs([]); setNotice(''); setProblem(''); setProgress(null); setSorted(null)
    let sawError = false
    const log = (message: string) => setLogs((current) => [...current.slice(-199), message])
    try {
      const response = await fetch(`${API}/predict/jobs/${activeId}/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ layers, settings: { dataset, batchSize, cpuThreads, thresholdPercent: threshold } }),
      })
      if (!response.ok || !response.body) throw new Error('The local backend refused the prediction run.')
      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      const handleLine = (line: string) => {
        if (!line.trim()) return
        try {
          const data = JSON.parse(line)
          if (data.type === 'log') log(data.message)
          if (data.type === 'progress') {
            setProgress({ done: data.done, total: data.total, current: data.current })
            log(`${data.done.toLocaleString()} of ${data.total.toLocaleString()} pictures done (${data.seconds}s)`)
          }
          if (data.type === 'done') {
            log(`Finished in ${data.seconds}s — ${data.summary.predicted.toLocaleString()} picture(s) labelled, ${data.summary.needsReview.toLocaleString()} need a human check.`)
            setPreview(data.preview || [])
            setCsvUrl(data.csvUrl || '')
            setNotice('Results are ready. Download the spreadsheet, or copy the pictures into one folder per label — your originals stay untouched.')
            onNotify('Batch prediction finished ✔')
          }
          if (data.type === 'error') {
            sawError = true
            setProblem(data.message)
            log(`Error: ${data.message}`)
          }
        } catch { /* partial line */ }
      }
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const parts = buffer.split('\n')
        buffer = parts.pop() ?? ''
        for (const line of parts) handleLine(line)
      }
      buffer += decoder.decode()
      if (buffer.trim()) handleLine(buffer)
      if (!sawError) await loadJobs(activeId)
    } catch (error) {
      // Never invent predictions: if the engine cannot run, say so.
      setProblem(error instanceof Error ? error.message : 'Prediction stopped. CNNbuddy will not guess results it did not compute.')
    } finally { setRunning(false); setProgress(null) }
  }

  const sortPictures = async () => {
    if (!activeId) return
    setBusy(true); setNotice(''); setProblem('')
    try {
      const form = new FormData()
      form.append('thresholdPercent', String(threshold))
      const response = await fetch(`${API}/predict/jobs/${activeId}/sort`, { method: 'POST', body: form })
      const data = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error((data as { detail?: string }).detail || 'Sorting did not work.')
      setSorted(data as SortResult)
      await loadJobs(activeId)
      setNotice(`Copied ${data.copied} picture(s) into ${data.folders.length} folder(s). ${data.needsReview} went to the review folder. ${data.note}`)
    } catch (error) {
      setProblem(error instanceof Error ? error.message : 'Sorting did not work.')
    } finally { setBusy(false) }
  }

  const deleteJob = async (id: string) => {
    if (!window.confirm('Delete this prediction job? Its pictures, results and sorted copies are removed from this computer. Your original files, wherever they came from, are not touched.')) return
    setBusy(true)
    try {
      await request(`${API}/predict/jobs/${id}`, { method: 'DELETE' })
      await loadJobs()
      setNotice('Job deleted from this computer.')
    } catch (error) {
      setProblem(error instanceof Error ? error.message : 'Deleting did not work.')
    } finally { setBusy(false) }
  }

  const summary = activeJob?.summary || null
  const percentDone = progress && progress.total ? Math.round((progress.done / progress.total) * 100) : 0

  return (
    <div className="view-scroll">
      <div className="view-inner predict">
        <div className="view-hero">
          <h1>Use my model <span className="pro-badge">New</span></h1>
          <p>Point the model you trained at your own pictures and get a spreadsheet back: the best guess for each file, how confident it is, and its next two guesses. Everything runs on this computer — nothing is uploaded anywhere.</p>
        </div>

        <div className="predict-honesty panel">
          <strong>What this does and does not do</strong>
          <ul>
            <li>It uses the weights from your <strong>last training run</strong> on this PC and the canvas model that is open right now. If they do not match, it stops and tells you instead of guessing.</li>
            <li><strong>Confidence is the model's own opinion</strong>, not a guarantee. Set a review level and check that pile by hand before trusting the results.</li>
            <li>It reads <strong>pictures only</strong> — JPG, PNG, BMP, WEBP. It cannot read text inside a picture (no OCR), and it does not work with CSV/table models.</li>
            <li>Sorting <strong>copies</strong> your pictures into folders. It never moves, renames or deletes your originals.</li>
            <li>If the local engine is not running, this screen shows an error. It will never show invented results.</li>
          </ul>
        </div>

        <div className="predict-columns">
          <div className="predict-left">
            <section className="panel">
              <h2>1 · Add your pictures</h2>
              <p className="hint">Choose a folder's worth of pictures, or a ZIP of them. Labels are not needed — that is the point. Limits: {limits.maxImagesPerJob.toLocaleString()} pictures and {formatBytes(limits.maxUploadBytes)} per job, 25 MB per picture. CNNbuddy keeps the last {limits.maxStoredJobs} jobs and removes older ones automatically.</p>
              <input aria-label="Job name (optional)" value={jobName} maxLength={80} placeholder="Optional name, e.g. March product photos" onChange={(event) => setJobName(event.target.value)} />
              <label className="home-cta predict-picker">
                {busy ? 'Working…' : 'Choose pictures or a ZIP'}
                <input type="file" hidden multiple disabled={busy || !backendOnline} accept=".jpg,.jpeg,.png,.bmp,.webp,.zip"
                       onChange={(event) => { void addPictures(event.target.files); event.currentTarget.value = '' }} />
              </label>
              {!backendOnline && <p className="hint predict-warn">The local Python engine is not responding. Start CNNbuddy with its normal start command, then return here.</p>}
            </section>

            <section className="panel">
              <h2>2 · Your jobs</h2>
              {jobs.length === 0 ? <p className="hint">No batch jobs yet. Add pictures to create one.</p> : jobs.map((job) => (
                <div className={`predict-job ${activeId === job.id ? 'active' : ''}`} key={job.id}>
                  <button className="predict-job-pick" onClick={() => setActiveId(job.id)}>
                    <strong>{job.name}</strong>
                    <span>{job.images.toLocaleString()} picture{job.images === 1 ? '' : 's'} · {formatBytes(job.bytes)} · {job.summary ? `${job.summary.predicted.toLocaleString()} labelled` : job.status}</span>
                  </button>
                  <button className="home-cta danger" disabled={busy || running} onClick={() => deleteJob(job.id)}>Delete</button>
                </div>
              ))}
              {activeJob && <p className="hint">
                Added {new Date(activeJob.created * 1000).toLocaleString()}.
                {activeJob.overLimit ? ` ${activeJob.overLimit.toLocaleString()} picture(s) were left out because they were over the per-job limit.` : ''}
                {activeJob.skippedNotImage ? ` ${activeJob.skippedNotImage} non-picture file(s) skipped.` : ''}
                {activeJob.skippedOversize ? ` ${activeJob.skippedOversize} oversized picture(s) skipped.` : ''}
                {activeJob.error ? ` Last problem: ${activeJob.error}` : ''}
              </p>}
            </section>
          </div>

          <section className="panel predict-main">
            <h2>3 · Run it on the model you trained</h2>
            <div className="predict-model">
              <div>
                <label>Model on the canvas</label>
                <p className="hint">{trainable ? `${layers.filter((layer) => !['start', 'end', 'note'].includes(layer.type)).length} trainable block(s)` : 'Empty canvas — build and train a model first.'}</p>
              </div>
              <div>
                <label>Trained on</label>
                <p className="hint">{isCsvDataset ? 'A CSV/table dataset — batch prediction needs a picture dataset.' : dataset ? dataset.replace('custom:', 'your folder: ') : 'No dataset chosen yet — pick one in the Train panel and train first.'}</p>
              </div>
            </div>

            <div className="predict-settings">
              <div>
                <label htmlFor="predict-threshold">Send to the review pile below this confidence</label>
                <input id="predict-threshold" type="number" min={0} max={95} step={5} value={threshold}
                       onChange={(event) => setThreshold(Math.min(95, Math.max(0, Number(event.target.value) || 0)))} />
                <small>Percent. 70 is a sensible start: anything the model is less sure about lands in “{`_needs review`}” for a human.</small>
              </div>
              <div>
                <label htmlFor="predict-batch">Pictures at a time</label>
                <input id="predict-batch" type="number" min={1} max={64} step={1} value={batchSize}
                       onChange={(event) => setBatchSize(Math.min(64, Math.max(1, Number(event.target.value) || 1)))} />
                <small>Lower uses less memory. Higher is a little faster on a modern CPU.</small>
              </div>
              <div>
                <label htmlFor="predict-threads">CPU threads</label>
                <input id="predict-threads" type="number" min={1} max={4} step={1} value={cpuThreads}
                       onChange={(event) => setCpuThreads(Math.min(4, Math.max(1, Number(event.target.value) || 1)))} />
                <small>Capped at 4 so your computer stays usable. This still warms the machine and uses battery.</small>
              </div>
            </div>

            <button className="home-cta primary predict-run" disabled={running || busy || !backendOnline || !activeId || !trainable || !dataset || isCsvDataset}
                    onClick={runPrediction}>
              {running ? 'Predicting…' : 'Run prediction'}
            </button>
            {!activeId && <small>Add pictures first.</small>}
            {activeId && !trainable && <small>The canvas has no trainable blocks — build a model in the CNN Maker first.</small>}
            {activeId && trainable && !dataset && <small>Choose a dataset in the Train panel and train the model first.</small>}
            {isCsvDataset && <small>CSV/table models are not picture models, so this screen cannot use them.</small>}

            {running && progress && <div className="predict-progress">
              <div className="predict-bar"><span style={{ width: `${percentDone}%` }} /></div>
              <small>{progress.done.toLocaleString()} / {progress.total.toLocaleString()} pictures · {percentDone}% · {progress.current}</small>
            </div>}

            {logs.length > 0 && <pre className="predict-log">{logs.slice(-12).join('\n')}</pre>}

            {summary && <>
              <h2>4 · Results</h2>
              <div className="predict-summary">
                <div><strong>{summary.predicted.toLocaleString()}</strong><span>pictures labelled</span></div>
                <div><strong>{summary.averageConfidencePercent}%</strong><span>average confidence</span></div>
                <div><strong>{summary.needsReview.toLocaleString()}</strong><span>need a human check</span></div>
                <div><strong>{summary.unreadable.toLocaleString()}</strong><span>could not be read</span></div>
              </div>
              {summary.perLabel.length > 0 && <div className="predict-labels">
                {summary.perLabel.map((label) => <span key={label.name} className="predict-label">{label.name} <strong>{label.count.toLocaleString()}</strong></span>)}
              </div>}

              <div className="predict-actions">
                {csvUrl && <a className="home-cta" href={csvUrl} download>Download spreadsheet (CSV)</a>}
                <button className="home-cta" disabled={busy || running} onClick={sortPictures}>Copy into one folder per label</button>
              </div>
              <small>The spreadsheet opens in Excel, Libre Office or Google Sheets. It has one line per picture: file name, best guess, confidence, second and third guesses, and a yes/no “needs review” column at the {summary.thresholdPercent}% level you chose.</small>

              {sorted && <div className="predict-sorted">
                <strong>Copied {sorted.copied.toLocaleString()} picture(s)</strong>
                <p className="hint">{sorted.note} They are in CNNbuddy's data folder: <code>{sorted.outputFolder}</code></p>
                <div className="predict-labels">
                  {sorted.folders.map((folder) => <span key={folder.name} className="predict-label">{folder.name} <strong>{folder.count.toLocaleString()}</strong></span>)}
                </div>
                {sorted.missing > 0 && <small className="predict-warn">{sorted.missing} file(s) listed in the results could not be found in this job and were skipped.</small>}
              </div>}

              <div className="predict-table-wrap">
                <table className="predict-table">
                  <thead><tr><th>File</th><th>Best guess</th><th>Confidence</th><th>Next guesses</th><th>Check by hand?</th></tr></thead>
                  <tbody>
                    {preview.map((row) => {
                      const best = row.top?.[0]
                      const rest = (row.top || []).slice(1)
                      const review = Boolean(row.error) || !best || best.percent < summary.thresholdPercent
                      return <tr key={row.file}>
                        <td className="predict-file">{row.file}</td>
                        <td>{row.error ? '—' : best?.name}</td>
                        <td>{row.error ? '—' : <span className={`predict-confidence ${confidenceTone(best?.percent ?? 0, summary.thresholdPercent)}`}>{best?.percent.toFixed(1)}%</span>}</td>
                        <td className="predict-rest">{row.error ? row.error : rest.map((guess) => `${guess.name} ${guess.percent.toFixed(1)}%`).join(' · ') || '—'}</td>
                        <td>{review ? 'yes' : 'no'}</td>
                      </tr>
                    })}
                  </tbody>
                </table>
                {preview.length === 0 && <p className="hint">No rows to show yet.</p>}
                {summary.total > preview.length && <p className="hint">Showing the first {preview.length} of {summary.total.toLocaleString()} rows — download the spreadsheet for all of them.</p>}
              </div>
            </>}
          </section>
        </div>

        {problem && <div className="predict-notice error" role="alert">{problem}</div>}
        {notice && !problem && <div className="predict-notice" role="status">{notice}</div>}
      </div>
    </div>
  )
}
