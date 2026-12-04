import { useCallback, useEffect, useState } from 'react'
import type { LayerNode, TrainSettings } from '../lib/types'

/* One labelled picture. */
interface Guess { name: string; percent: number }
interface ResultRow { file: string; top: Guess[]; error?: string }
/* One labelled spreadsheet row: the user's own cells plus CNNbuddy's answers. */
interface TableResultRow {
  rowNumber: number
  row: string[]
  values: string[]
  predicted?: string
  predictedNumber?: number | null
  confidence?: number | null
  second?: string
  needsReview?: boolean
  outsideRange?: boolean
  actualLabel?: string
  problems?: string[]
}
interface LabelCount { name: string; count: number }
interface Summary {
  task?: 'category' | 'number'
  total: number
  predicted: number
  unreadable: number
  averageConfidencePercent?: number | null
  needsReview: number
  thresholdPercent: number
  perLabel?: { label?: string; name?: string; count: number }[]
  /* number-estimating runs */
  meanAbsoluteError?: number | null
  scoredRows?: number
  smallest?: number | null
  largest?: number | null
  outsideTrainingRange?: number
  agreementPercent?: number
  agreementRows?: number
}
interface TableModel {
  name: string
  task?: 'category' | 'number'
  label?: string
  labels?: string[]
  featureCount?: number
  hasWeights?: boolean
  createdAt?: number
  accuracy?: number | null
  meanAbsoluteError?: number | null
  rows?: { train?: number; test?: number }
}
interface Job {
  id: string
  kind?: 'images' | 'table'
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
  /* spreadsheet jobs */
  tableModel?: string
  task?: 'category' | 'number'
  label?: string
  labels?: string[]
  featureCount?: number
  rows?: number
  truncatedRows?: number
  skippedWidth?: number
  extraColumns?: string[]
  header?: string[]
  resultCounts?: { rows: number; review: number; blank: number } | null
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
const MAX_TABLE_BATCH = 256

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

function labelOf(entry: { label?: string; name?: string; count: number }) {
  return entry.label ?? entry.name ?? ''
}

export default function UseMyModel({ layers, settings, backendOnline, onNotify }: {
  layers: LayerNode[]
  settings: TrainSettings
  backendOnline: boolean
  onNotify: (message: string) => void
}) {
  const [jobs, setJobs] = useState<Job[]>([])
  const [tableModels, setTableModels] = useState<TableModel[]>([])
  const [activeId, setActiveId] = useState('')
  const [preview, setPreview] = useState<(ResultRow | TableResultRow)[]>([])
  const [csvUrl, setCsvUrl] = useState('')
  const [limits, setLimits] = useState({
    maxImagesPerJob: 5000, maxUploadBytes: 1073741824, maxStoredJobs: 5,
    maxTableRowsPerJob: 50000, maxTableBytes: 67108864,
  })
  const [busy, setBusy] = useState(false)
  const [running, setRunning] = useState(false)
  const [progress, setProgress] = useState<{ done: number; total: number; current: string } | null>(null)
  const [logs, setLogs] = useState<string[]>([])
  const [notice, setNotice] = useState('')
  const [problem, setProblem] = useState('')
  const [threshold, setThreshold] = useState(70)
  const [batchSize, setBatchSize] = useState(16)
  const [tableBatchSize, setTableBatchSize] = useState(64)
  const [cpuThreads, setCpuThreads] = useState(settings.cpuThreads ?? 2)
  const [sorted, setSorted] = useState<SortResult | null>(null)
  const [jobName, setJobName] = useState('')
  const [tableModel, setTableModel] = useState('')

  const activeJob = jobs.find((job) => job.id === activeId)
  const isTableJob = activeJob?.kind === 'table'
  const trainable = layers.some((layer) => !['start', 'end', 'note'].includes(layer.type))
  const dataset = settings.dataset || ''
  const isCsvDataset = dataset.toLowerCase().startsWith('csv:')
  const usableTableModels = tableModels.filter((model) => model.hasWeights)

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
    if (data.tables) {
      setTableModels(data.tables)
      setTableModel((current) => {
        const usable = (data.tables as TableModel[]).filter((model) => model.hasWeights)
        return usable.some((model) => model.name === current) ? current : usable[0]?.name || ''
      })
    }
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

  const addSpreadsheet = async (files: FileList | null) => {
    const file = files?.[0]
    if (!file) return
    if (!tableModel) { setProblem('Choose which spreadsheet model to use first — train one on a CSV in the Train panel.'); return }
    setBusy(true); setNotice(''); setProblem('')
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('tableModel', tableModel)
      form.append('name', jobName.trim() || file.name.replace(/\.[^.]+$/, ''))
      const data = await request(`${API}/predict/tables`, { method: 'POST', body: form })
      const job: Job = data.job
      await loadJobs(job.id)
      setJobName('')
      const model = usableTableModels.find((entry) => entry.name === job.tableModel)
      setNotice(`${(job.rows || 0).toLocaleString()} row(s) ready to label with “${job.tableModel}” (${formatBytes(job.bytes)}). `
        + `Columns are matched by name, so the order does not have to match your training file.`
        + (model?.task === 'number' ? ' It will estimate a number for each row.' : ` It will pick one of ${(job.labels || []).length} answers for “${job.label}”.`)
        + ' Your file is only read — the answers go into a new spreadsheet.')
      onNotify('Spreadsheet added — choose Run when ready.')
    } catch (error) {
      setProblem(error instanceof Error ? error.message : 'Adding that spreadsheet did not work.')
    } finally { setBusy(false) }
  }

  const runPrediction = async () => {
    if (!activeId) return
    setRunning(true); setLogs([]); setNotice(''); setProblem(''); setProgress(null); setSorted(null)
    let sawError = false
    const log = (message: string) => setLogs((current) => [...current.slice(-199), message])
    const table = isTableJob
    try {
      const response = await fetch(`${API}/predict/jobs/${activeId}/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          layers,
          settings: table
            ? { batchSize: tableBatchSize, cpuThreads, thresholdPercent: threshold }
            : { dataset, batchSize, cpuThreads, thresholdPercent: threshold },
        }),
      })
      if (!response.ok || !response.body) throw new Error('The local backend refused the run.')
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
            log(`${data.done.toLocaleString()} of ${data.total.toLocaleString()} ${table ? 'rows' : 'pictures'} done (${data.seconds}s)`)
          }
          if (data.type === 'done') {
            if (table) {
              const summary = data.summary as Summary
              log(summary.task === 'number'
                ? `Finished in ${data.seconds}s — ${summary.predicted.toLocaleString()} row(s) given an estimated number; ${summary.needsReview.toLocaleString()} flagged for a human check.`
                : `Finished in ${data.seconds}s — ${summary.predicted.toLocaleString()} row(s) labelled; ${summary.needsReview.toLocaleString()} flagged for a human check.`)
              setNotice('Results are ready. Download the labelled spreadsheet — it is your own rows with CNNbuddy’s answers added, and the file you uploaded was not changed.')
            } else {
              log(`Finished in ${data.seconds}s — ${data.summary.predicted.toLocaleString()} picture(s) labelled, ${data.summary.needsReview.toLocaleString()} need a human check.`)
              setNotice('Results are ready. Download the spreadsheet, or copy the pictures into one folder per label — your originals stay untouched.')
            }
            setPreview(data.preview || [])
            setCsvUrl(data.csvUrl || '')
            onNotify(table ? 'Spreadsheet labelled ✔' : 'Batch prediction finished ✔')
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
      // Never invent results: if the engine cannot run, say so.
      setProblem(error instanceof Error ? error.message : 'The run stopped. CNNbuddy will not show results it did not compute.')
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
    const job = jobs.find((entry) => entry.id === id)
    const what = job?.kind === 'table' ? 'its spreadsheet, results and the labelled copy' : 'its pictures, results and sorted copies'
    if (!window.confirm(`Delete this run? ${what} are removed from this computer. Your original files, wherever they came from, are not touched.`)) return
    setBusy(true)
    try {
      await request(`${API}/predict/jobs/${id}`, { method: 'DELETE' })
      await loadJobs()
      setNotice('Run deleted from this computer.')
    } catch (error) {
      setProblem(error instanceof Error ? error.message : 'Deleting did not work.')
    } finally { setBusy(false) }
  }

  const summary = activeJob?.summary || null
  const percentDone = progress && progress.total ? Math.round((progress.done / progress.total) * 100) : 0
  const tablePreview = preview as TableResultRow[]
  const picturePreview = preview as ResultRow[]
  const tableHead = activeJob?.header || []
  const shownColumns = tableHead.slice(0, 6)
  const answerLabel = activeJob?.label || 'answer'
  const answerColumns = activeJob?.task === 'number'
    ? [`predicted_${answerLabel}`, 'outside training range', 'check by hand?']
    : [`predicted_${answerLabel}`, 'confidence %', 'next guess', 'next %', 'check by hand?']
  const canRunPictures = Boolean(activeId) && trainable && Boolean(dataset) && !isCsvDataset
  const canRunTable = Boolean(activeId) && Boolean(activeJob?.tableModel) && (activeJob?.rows || 0) > 0

  return (
    <div className="view-scroll">
      <div className="view-inner predict">
        <div className="view-hero">
          <h1>Use my model <span className="pro-badge">New</span></h1>
          <p>Point a model you trained at your own files and get a spreadsheet back. Pictures: the best guess for each file, how confident it is, and its next two guesses. Spreadsheets: your own rows with an answer added to each one. Everything runs on this computer — nothing is uploaded anywhere.</p>
        </div>

        <div className="predict-honesty panel">
          <strong>What this does and does not do</strong>
          <ul>
            <li><strong>Pictures</strong> use the weights from your last training run plus the canvas that is open now. If they do not match, it stops and tells you instead of guessing.</li>
            <li><strong>Spreadsheets</strong> use the model you saved when you trained on a CSV. Its shape is stored beside the weights, so the run does not depend on your canvas and cannot quietly use a different model.</li>
            <li><strong>Confidence is the model's own opinion</strong>, not a guarantee. Set a review level and check that pile by hand before trusting the results.</li>
            <li>A spreadsheet's columns are matched <strong>by name</strong>. If a column the model learned from is missing, the run is refused rather than guessed. Extra columns are carried through untouched.</li>
            <li>It reads <strong>pictures or CSV rows</strong>. It cannot read text inside a picture (no OCR), cannot understand long free-text columns, and it finds patterns in the rows you trained on — not causes.</li>
            <li>Results are written to <strong>new files</strong>: sorting copies pictures into folders, and labelling writes a new CSV. Your originals are never moved, renamed or changed.</li>
            <li>If the local engine is not running, this screen shows an error. It will never show invented results.</li>
          </ul>
        </div>

        <div className="predict-columns">
          <div className="predict-left">
            <section className="panel">
              <h2>1 · Add your pictures</h2>
              <p className="hint">Choose a folder's worth of pictures, or a ZIP of them. Labels are not needed — that is the point. Limits: {limits.maxImagesPerJob.toLocaleString()} pictures and {formatBytes(limits.maxUploadBytes)} per job, 25 MB per picture. CNNbuddy keeps the last {limits.maxStoredJobs} runs and removes older ones automatically.</p>
              <input aria-label="Run name (optional)" value={jobName} maxLength={80} placeholder="Optional name, e.g. March product photos" onChange={(event) => setJobName(event.target.value)} />
              <label className="home-cta predict-picker">
                {busy ? 'Working…' : 'Choose pictures or a ZIP'}
                <input type="file" hidden multiple disabled={busy || !backendOnline} accept=".jpg,.jpeg,.png,.bmp,.webp,.tif,.tiff,.gif,.heic,.heif,.zip"
                       onChange={(event) => { void addPictures(event.target.files); event.currentTarget.value = '' }} />
              </label>
              {!backendOnline && <p className="hint predict-warn">The local Python engine is not responding. Start CNNbuddy with its normal start command, then return here.</p>}
            </section>

            <section className="panel">
              <h2>2 · Or label a spreadsheet</h2>
              <p className="hint">Train on a CSV first (Train panel → your spreadsheet → Train). The saved model then appears here, and you can label a <strong>new</strong> CSV with the same columns — no answer column needed.</p>
              {usableTableModels.length === 0 ? (
                <p className="hint predict-warn">No saved spreadsheet models yet. Upload a CSV in the Train panel, pick the answer column, and press Train.</p>
              ) : (
                <>
                  <label>Spreadsheet model
                    <select value={tableModel} disabled={busy} onChange={(event) => setTableModel(event.target.value)}>
                      {usableTableModels.map((model) => (
                        <option key={model.name} value={model.name}>
                          {model.name} — {model.task === 'number'
                            ? `estimates ${model.label || 'a number'}`
                            : `${(model.labels || []).length} answers for ${model.label || 'the answer column'}`}
                          {model.rows?.train ? ` (${model.rows.train} rows trained)` : ''}
                        </option>
                      ))}
                    </select>
                    <small>
                      {(() => {
                        const model = usableTableModels.find((entry) => entry.name === tableModel)
                        if (!model) return 'Pick a model to see what it learned.'
                        const score = model.task === 'number'
                          ? (model.meanAbsoluteError != null ? `average mistake ${model.meanAbsoluteError} on rows it had not seen` : 'no score recorded')
                          : (model.accuracy != null ? `${(model.accuracy * 100).toFixed(1)}% correct on rows it had not seen` : 'no score recorded')
                        return `${model.featureCount ?? 0} input number(s) per row · ${score}`
                      })()}
                    </small>
                  </label>
                  <label className="home-cta predict-picker">
                    {busy ? 'Working…' : 'Choose a CSV to label'}
                    <input type="file" hidden disabled={busy || !backendOnline || !tableModel} accept=".csv,text/csv"
                           onChange={(event) => { void addSpreadsheet(event.target.files); event.currentTarget.value = '' }} />
                  </label>
                  <small>Limits: {formatBytes(limits.maxTableBytes)} and {limits.maxTableRowsPerJob.toLocaleString()} rows per run. The answers go into a new CSV — your file is only read.</small>
                </>
              )}
            </section>

            <section className="panel">
              <h2>3 · Your runs</h2>
              {jobs.length === 0 ? <p className="hint">No runs yet. Add pictures or a spreadsheet to create one.</p> : jobs.map((job) => (
                <div className={`predict-job ${activeId === job.id ? 'active' : ''}`} key={job.id}>
                  <button className="predict-job-pick" onClick={() => setActiveId(job.id)}>
                    <strong>{job.kind === 'table' ? '📄 ' : '🖼️ '}{job.name}</strong>
                    <span>{job.kind === 'table'
                      ? `${(job.rows || 0).toLocaleString()} row${job.rows === 1 ? '' : 's'} · ${job.tableModel} · ${job.summary ? `${job.summary.predicted.toLocaleString()} answered` : job.status}`
                      : `${job.images.toLocaleString()} picture${job.images === 1 ? '' : 's'} · ${formatBytes(job.bytes)} · ${job.summary ? `${job.summary.predicted.toLocaleString()} labelled` : job.status}`}</span>
                  </button>
                  <button className="home-cta danger" disabled={busy || running} onClick={() => deleteJob(job.id)}>Delete</button>
                </div>
              ))}
              {activeJob && <p className="hint">
                Added {new Date(activeJob.created * 1000).toLocaleString()}.
                {activeJob.kind === 'table' ? (
                  <>
                    {activeJob.truncatedRows ? ` ${activeJob.truncatedRows.toLocaleString()} row(s) were left out because they were over the per-run limit.` : ''}
                    {activeJob.skippedWidth ? ` ${activeJob.skippedWidth} row(s) do not match the header's column count and will be skipped.` : ''}
                    {activeJob.extraColumns?.length ? ` Extra column(s) carried through untouched: ${activeJob.extraColumns.join(', ')}.` : ''}
                  </>
                ) : (
                  <>
                    {activeJob.overLimit ? ` ${activeJob.overLimit.toLocaleString()} picture(s) were left out because they were over the per-job limit.` : ''}
                    {activeJob.skippedNotImage ? ` ${activeJob.skippedNotImage} non-picture file(s) skipped.` : ''}
                    {activeJob.skippedOversize ? ` ${activeJob.skippedOversize} oversized picture(s) skipped.` : ''}
                  </>
                )}
                {activeJob.error ? ` Last problem: ${activeJob.error}` : ''}
              </p>}
            </section>
          </div>

          <section className="panel predict-main">
            <h2>4 · Run it</h2>
            {!activeJob && <p className="hint">Add pictures or a spreadsheet first — then the run settings appear here.</p>}

            {activeJob && isTableJob && <>
              <div className="predict-model">
                <div>
                  <label>Spreadsheet model</label>
                  <p className="hint">{activeJob.tableModel || 'none chosen'} — rebuilt from the shape saved when you trained it.</p>
                </div>
                <div>
                  <label>Answering</label>
                  <p className="hint">{activeJob.task === 'number'
                    ? `estimating the number in “${activeJob.label}”`
                    : `picking one of ${(activeJob.labels || []).length} answers for “${activeJob.label}”`}</p>
                </div>
                <div>
                  <label>Rows to label</label>
                  <p className="hint">{(activeJob.rows || 0).toLocaleString()} · {activeJob.featureCount || 0} input number(s) each</p>
                </div>
              </div>

              <div className="predict-settings">
                {activeJob.task !== 'number' && <div>
                  <label htmlFor="predict-threshold">Flag for review below this confidence</label>
                  <input id="predict-threshold" type="number" min={0} max={95} step={5} value={threshold}
                         onChange={(event) => setThreshold(Math.min(95, Math.max(0, Number(event.target.value) || 0)))} />
                  <small>Percent. 70 is a sensible start. Rows with empty cells or words the model has never seen are flagged too.</small>
                </div>}
                <div>
                  <label htmlFor="predict-table-batch">Rows at a time</label>
                  <input id="predict-table-batch" type="number" min={1} max={MAX_TABLE_BATCH} step={1} value={tableBatchSize}
                         onChange={(event) => setTableBatchSize(Math.min(MAX_TABLE_BATCH, Math.max(1, Number(event.target.value) || 1)))} />
                  <small>Rows are tiny, so a bigger batch is usually faster. Capped at {MAX_TABLE_BATCH}.</small>
                </div>
                <div>
                  <label htmlFor="predict-table-threads">CPU threads</label>
                  <input id="predict-table-threads" type="number" min={1} max={4} step={1} value={cpuThreads}
                         onChange={(event) => setCpuThreads(Math.min(4, Math.max(1, Number(event.target.value) || 1)))} />
                  <small>Capped at 4 so your computer stays usable.</small>
                </div>
              </div>

              <button className="home-cta primary predict-run" disabled={running || busy || !backendOnline || !canRunTable}
                      onClick={runPrediction}>
                {running ? 'Labelling rows…' : 'Label this spreadsheet'}
              </button>
              {!canRunTable && <small>Add a CSV to this run first.</small>}
            </>}

            {activeJob && !isTableJob && <>
              <div className="predict-model">
                <div>
                  <label>Model on the canvas</label>
                  <p className="hint">{trainable ? `${layers.filter((layer) => !['start', 'end', 'note'].includes(layer.type)).length} trainable block(s)` : 'Empty canvas — build and train a model first.'}</p>
                </div>
                <div>
                  <label>Trained on</label>
                  <p className="hint">{isCsvDataset ? 'A spreadsheet dataset — use the spreadsheet run above for that model.' : dataset ? dataset.replace('custom:', 'your folder: ') : 'No dataset chosen yet — pick one in the Train panel and train first.'}</p>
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

              <button className="home-cta primary predict-run" disabled={running || busy || !backendOnline || !canRunPictures}
                      onClick={runPrediction}>
                {running ? 'Predicting…' : 'Run prediction'}
              </button>
              {activeId && !trainable && <small>The canvas has no trainable blocks — build a model in the CNN Maker first.</small>}
              {activeId && trainable && !dataset && <small>Choose a dataset in the Train panel and train the model first.</small>}
              {isCsvDataset && <small>That is a spreadsheet dataset — use “Or label a spreadsheet” on the left instead.</small>}
            </>}

            {running && progress && <div className="predict-progress">
              <div className="predict-bar"><span style={{ width: `${percentDone}%` }} /></div>
              <small>{progress.done.toLocaleString()} / {progress.total.toLocaleString()} {isTableJob ? 'rows' : 'pictures'} · {percentDone}% · {progress.current}</small>
            </div>}

            {logs.length > 0 && <pre className="predict-log">{logs.slice(-12).join('\n')}</pre>}

            {summary && isTableJob && <>
              <h2>5 · Results</h2>
              {summary.task === 'number' ? (
                <div className="predict-summary">
                  <div><strong>{summary.predicted.toLocaleString()}</strong><span>rows given a number</span></div>
                  <div><strong>{summary.meanAbsoluteError ?? '—'}</strong><span>average mistake{summary.scoredRows ? ` (vs ${summary.scoredRows} known answers)` : ''}</span></div>
                  <div><strong>{(summary.outsideTrainingRange || 0).toLocaleString()}</strong><span>outside the range it learned</span></div>
                  <div><strong>{summary.needsReview.toLocaleString()}</strong><span>flagged for a human</span></div>
                </div>
              ) : (
                <div className="predict-summary">
                  <div><strong>{summary.predicted.toLocaleString()}</strong><span>rows labelled</span></div>
                  <div><strong>{summary.averageConfidencePercent ?? '—'}%</strong><span>average confidence</span></div>
                  <div><strong>{summary.needsReview.toLocaleString()}</strong><span>flagged for a human</span></div>
                  <div><strong>{summary.unreadable.toLocaleString()}</strong><span>could not be answered</span></div>
                </div>
              )}
              {summary.agreementPercent != null && <p className="hint">This file already contained {summary.agreementRows} known answer(s): CNNbuddy agreed with {summary.agreementPercent}% of them. That is a rough check on this file, not a proper score — the training score is the honest one.</p>}
              {(summary.perLabel || []).length > 0 && <div className="predict-labels">
                {(summary.perLabel || []).map((entry) => <span key={labelOf(entry)} className="predict-label">{labelOf(entry)} <strong>{entry.count.toLocaleString()}</strong></span>)}
              </div>}
              {summary.task === 'number' && summary.smallest != null && <p className="hint">Estimated values ran from {summary.smallest} to {summary.largest}. Compare the average mistake with that spread: if the mistake is a large share of the spread, the model is not useful yet.</p>}

              <div className="predict-actions">
                {csvUrl && <a className="home-cta" href={csvUrl} download>Download labelled spreadsheet (CSV)</a>}
              </div>
              <small>The download is your own rows in their original columns, with {answerColumns.length} new column(s) added: {answerColumns.join(', ')}. Written with a byte-order mark so Excel and Libre Office show it correctly. The file you uploaded was not changed.</small>

              <div className="predict-table-wrap">
                <table className="predict-table">
                  <thead><tr>
                    <th>#</th>
                    {shownColumns.map((column) => <th key={column}>{column}</th>)}
                    {answerColumns.map((column) => <th key={column}>{column}</th>)}
                  </tr></thead>
                  <tbody>
                    {tablePreview.map((row) => <tr key={row.rowNumber}>
                      <td>{row.rowNumber}</td>
                      {shownColumns.map((column, index) => <td key={column} className="predict-file">{row.row[index] ?? ''}</td>)}
                      {(row.values || []).map((value, index) => (
                        <td key={index}>{index === 1 && row.confidence != null
                          ? <span className={`predict-confidence ${confidenceTone(row.confidence, summary.thresholdPercent)}`}>{value}%</span>
                          : value}</td>
                      ))}
                    </tr>)}
                  </tbody>
                </table>
                {tablePreview.length === 0 && <p className="hint">No rows to show yet.</p>}
                {summary.total > tablePreview.length && <p className="hint">Showing the first {tablePreview.length} of {summary.total.toLocaleString()} rows — download the spreadsheet for all of them.</p>}
              </div>
            </>}

            {summary && !isTableJob && <>
              <h2>5 · Results</h2>
              <div className="predict-summary">
                <div><strong>{summary.predicted.toLocaleString()}</strong><span>pictures labelled</span></div>
                <div><strong>{summary.averageConfidencePercent ?? '—'}%</strong><span>average confidence</span></div>
                <div><strong>{summary.needsReview.toLocaleString()}</strong><span>need a human check</span></div>
                <div><strong>{summary.unreadable.toLocaleString()}</strong><span>could not be read</span></div>
              </div>
              {(summary.perLabel || []).length > 0 && <div className="predict-labels">
                {(summary.perLabel || []).map((entry) => <span key={labelOf(entry)} className="predict-label">{labelOf(entry)} <strong>{entry.count.toLocaleString()}</strong></span>)}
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
                    {picturePreview.map((row) => {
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
                {picturePreview.length === 0 && <p className="hint">No rows to show yet.</p>}
                {summary.total > picturePreview.length && <p className="hint">Showing the first {picturePreview.length} of {summary.total.toLocaleString()} rows — download the spreadsheet for all of them.</p>}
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
