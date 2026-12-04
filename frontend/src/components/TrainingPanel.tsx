import { useEffect, useState } from 'react'
import { LayerNode, TrainSettings } from '../lib/types'
import CustomDatasets, { CustomDataset } from './CustomDatasets'

interface HealthReport {
  dataset: string
  kind: string
  ok: boolean
  summary: string
  classes?: { name: string; count: number; broken?: number }[]
  total?: number
  broken?: number
  sizeRange?: [number | null, number | null] | null
  warnings?: string[]
  tips?: string[]
  /* spreadsheet datasets only */
  task?: 'category' | 'number'
  taskWhy?: string
  labelColumn?: string
  featureCount?: number
  trainRows?: number
  testRows?: number
  notes?: string[]
}

interface TableColumn { name: string; kind: 'number' | 'category' | 'skipped'; reason?: string; width?: number }

interface TableInfo {
  task?: 'category' | 'number'
  taskWhy?: string
  labelColumn?: string
  labels?: string[]
  featureCount?: number
  columns?: TableColumn[]
  rows?: { train?: number; test?: number; usable?: number }
  notes?: string[]
}

interface Props {
  layers: LayerNode[]
  settings: TrainSettings
  onChange: (s: TrainSettings) => void
  training: boolean
  onTrain: () => void
  backendOnline: boolean
  datasets: CustomDataset[]
  onDatasetsChanged: () => Promise<void>
  onNotify: (msg: string) => void
}

export default function TrainingPanel({ layers, settings, onChange, training, onTrain, backendOnline, datasets, onDatasetsChanged, onNotify }: Props) {
  const [checking, setChecking] = useState(false)
  const [health, setHealth] = useState<HealthReport | null>(null)
  const [healthLoading, setHealthLoading] = useState(false)
  const [tableInfo, setTableInfo] = useState<TableInfo | null>(null)
  const [tableLoading, setTableLoading] = useState(false)

  const set = (k: keyof TrainSettings, v: string | number | boolean) => onChange({ ...settings, [k]: v })

  useEffect(() => { setHealth(null) }, [settings.dataset])

  const isImageDataset = settings.dataset.startsWith('custom:')
  const isCsvDataset = settings.dataset.startsWith('csv:')

  /* When a spreadsheet is chosen, ask the backend what it makes of the columns —
     which are numbers, which are repeated words, which will be ignored and why,
     and whether the answer column looks like a group or a number. Read-only. */
  useEffect(() => {
    if (!isCsvDataset || !backendOnline) { setTableInfo(null); return }
    let cancelled = false
    setTableLoading(true)
    fetch(`/api/datasets/csv/${encodeURIComponent(settings.dataset.slice(4))}/columns`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => { if (!cancelled) setTableInfo(data) })
      .catch(() => { if (!cancelled) setTableInfo(null) })
      .finally(() => { if (!cancelled) setTableLoading(false) })
    return () => { cancelled = true }
  }, [settings.dataset, isCsvDataset, backendOnline])

  const selectDataset = (id: string) => onChange({ ...settings, dataset: id, labelColumn: undefined, tableTask: 'auto' })

  const handleUploaded = async (id: string) => {
    await onDatasetsChanged()
    set('dataset', id)
    onNotify('Dataset uploaded ✔')
  }


  const checkModel = async () => {
    if (!backendOnline) { onNotify('Model check needs the Python backend running (start.sh)'); return }
    setChecking(true)
    try {
      const res = await fetch('/api/check-model', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ layers, dataset: settings.dataset }),
      })
      const data = await res.json().catch(() => null)
      const memory = data?.memory
      const cost = memory ? ` · about ${memory.weights} of weights, ${memory.training} while training${memory.ram ? ` of the ${memory.ram} this PC has` : ''}` : ''
      if (data?.ok) {
        onNotify(`✅ Model check passed — ${Number(data.params ?? 0).toLocaleString()} params, output ${(data.outputShape ?? []).join('×')}${cost}`)
        for (const warning of (memory?.warnings ?? [])) onNotify(`⚠️ ${warning}`)
      } else {
        onNotify(`Model check failed: ${data?.error ?? `backend error ${res.status}`}`)
      }
    } catch {
      onNotify('Model check failed — could not reach the backend')
    } finally {
      setChecking(false)
    }
  }

  const handleDelete = async (kind: string, name: string) => {
    if (!window.confirm(`Delete dataset "${name}"? This cannot be undone.`)) return
    await fetch(`/api/datasets/${kind}/${encodeURIComponent(name)}`, { method: 'DELETE' })
    await onDatasetsChanged()
    if (settings.dataset === `${kind}:${name}`) set('dataset', 'mnist')
    onNotify('Dataset deleted')
  }

  const checkHealth = async () => {
    if (!backendOnline) { onNotify('Health check needs the Python backend'); return }
    setHealthLoading(true)
    setHealth(null)
    try {
      const res = await fetch('/api/datasets/health', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: settings.dataset }),
      })
      const data = await res.json()
      setHealth(data)
    } catch {
      onNotify('Health check failed — is the backend running?')
    } finally {
      setHealthLoading(false)
    }
  }

  const builtin = [
    { id: 'mnist', name: 'MNIST — handwritten digits (0-9)' },
    { id: 'fashion', name: 'Fashion-MNIST — clothes' },
    { id: 'cifar10', name: 'CIFAR-10 — animals & vehicles' },
  ]
  const custom = datasets.filter((d) => d.kind !== 'builtin')

  return (
    <div className="panel">
      <h3>📊 Dataset & Training</h3>

      <label>Dataset
        <select value={settings.dataset} onChange={(e) => selectDataset(e.target.value)}>
          <option value="">Choose a dataset… (nothing selected by default)</option>
          <optgroup label="Optional built-in examples (download when selected)">
            {builtin.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </optgroup>
          {custom.length > 0 && (
            <optgroup label="My datasets">
              {custom.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </optgroup>
          )}
        </select>
      </label>

      <p className="hint">CNNbuddy starts with no dataset or pre-trained AI. Choose an optional built-in example, or explicitly pick your own files below. Your selected files are copied into CNNbuddy’s local app storage on this PC; training reads examples in batches (CSV files are indexed and fetched by row). CNNbuddy does not keep watching the original drive folder.</p>
      <CustomDatasets
        datasets={datasets}
        selected={settings.dataset}
        onSelect={selectDataset}
        onUploaded={handleUploaded}
        onDelete={handleDelete}
        backendOnline={backendOnline}
      />

      <div className="health-row">
        <button className="health-btn" onClick={checkHealth} disabled={healthLoading}>
          {healthLoading ? '⏳ Checking…' : '🩺 Check this dataset'}
        </button>
        <span className="hint" style={{ margin: 0 }}>spots corrupt images, class imbalance &amp; size gaps before you waste a train</span>
      </div>
      {health && (
        <div className={`health-report ${health.ok ? 'good' : 'warn'}`} role="status">
          <strong>{health.ok ? '✔ ' : '⚠️ '}{health.summary}</strong>
          {health.classes && health.classes.length > 0 && (
            <div className="health-classes">
              {health.classes.map((c) => (
                <span key={c.name} className="health-chip" title={c.broken ? `${c.broken} unreadable file(s) skipped` : 'all files readable'}>
                  {c.name}: <b>{c.count}</b>{c.broken ? ` (+${c.broken} broken)` : ''}
                </span>
              ))}
            </div>
          )}
          {health.warnings && health.warnings.length > 0 && (
            <ul>{health.warnings.map((w) => <li key={w}>⚠ {w}</li>)}</ul>
          )}
          {health.tips && health.tips.length > 0 && (
            <ul className="health-tips">{health.tips.map((t) => <li key={t}>💡 {t}</li>)}</ul>
          )}
          {health.notes && health.notes.length > 0 && (
            <ul className="health-tips">{health.notes.map((n) => <li key={n}>📄 {n}</li>)}</ul>
          )}
        </div>
      )}

      {isCsvDataset && (
        <div className="table-picker">
          <div className="grid2">
            <label title="Which column holds the answer you want CNNbuddy to predict. Everything else is used as clues.">
              Answer column
              <select value={settings.labelColumn ?? ''} onChange={(e) => set('labelColumn', e.target.value)}>
                <option value="">Last column{tableInfo?.labelColumn ? ` (“${tableInfo.labelColumn}”)` : ''}</option>
                {(tableInfo?.columns ?? []).map((c) => (
                  <option key={c.name} value={c.name}>{c.name}</option>
                ))}
              </select>
              <small>What it should predict</small>
            </label>
            <label title="A named group is a category like yes/no or a city. A number is a value to estimate, like a price or a number of days.">
              Kind of answer
              <select value={settings.tableTask ?? 'auto'} onChange={(e) => set('tableTask', e.target.value)}>
                <option value="auto">Let CNNbuddy decide{tableInfo?.task ? ` — it says “${tableInfo.task === 'number' ? 'a number' : 'a named group'}”` : ''}</option>
                <option value="category">A named group (yes/no, city, status…)</option>
                <option value="number">A number to estimate (price, days, score…)</option>
              </select>
              <small>{tableInfo?.taskWhy ?? 'Many different numbers → estimate one; words or a few whole numbers → pick a group'}</small>
            </label>
          </div>

          {tableLoading && <p className="hint" style={{ margin: '4px 0' }}>⏳ Reading the spreadsheet…</p>}
          {tableInfo && (
            <div className="table-report">
              <p className="hint" style={{ margin: '0 0 6px' }}>
                <strong>{tableInfo.featureCount ?? 0}</strong> number(s) per row will be learned from ·
                {' '}<strong>{tableInfo.rows?.train ?? 0}</strong> rows for training ·
                {' '}<strong>{tableInfo.rows?.test ?? 0}</strong> held back for an honest score
                {tableInfo.task === 'number'
                  ? ` · estimating the number in “${tableInfo.labelColumn}”`
                  : ` · ${tableInfo.labels?.length ?? 0} possible answers for “${tableInfo.labelColumn}”`}
              </p>
              <ul className="table-columns">
                {(tableInfo.columns ?? []).map((c) => (
                  <li key={c.name} className={`tcol tcol-${c.kind}`}>
                    <span className="tcol-icon">{c.kind === 'number' ? '🔢' : c.kind === 'category' ? '🔤' : '🚫'}</span>
                    <strong>{c.name}</strong>
                    {c.name === tableInfo.labelColumn && <em> · the answer</em>}
                    {c.kind === 'category' && <span className="hint" style={{ display: 'inline' }}> → {c.width} yes/no flags</span>}
                    {c.kind === 'skipped' && <span className="hint" style={{ display: 'inline' }}> — {c.reason}</span>}
                  </li>
                ))}
              </ul>
              <p className="hint" style={{ margin: '6px 0 0' }}>
                Picture blocks (Conv2D, pooling, residual) are not used for a spreadsheet — a row has no pixels in it.
                Your <strong>Dense</strong>, <strong>Dropout</strong>, <strong>BatchNorm</strong> and activation blocks are used, in canvas order.
                With no Dense block on the canvas, CNNbuddy uses its standard small spreadsheet network and tells you so in the log.
              </p>
            </div>
          )}
        </div>
      )}

      <div className="grid2">
        <label>Epochs
          <input type="number" min={1} max={100} value={settings.epochs} onChange={(e) => set('epochs', Math.min(100, Math.max(1, Number(e.target.value) || 1)))} />
          <small>Times to go through data</small>
        </label>
        <label>Batch size
          <input type="number" min={1} max={128} value={settings.batchSize} onChange={(e) => set('batchSize', Math.min(128, Math.max(1, Number(e.target.value) || 1)))} />
          <small>{isCsvDataset ? 'Rows at once (max 128)' : 'Images at once (max 128)'}</small>
        </label>
        <label>Learning rate
          <input type="number" step="0.0001" min={0} value={settings.learningRate} onChange={(e) => set('learningRate', Number(e.target.value))} />
          <small>How fast it learns</small>
        </label>
        <label title="Limits how many CPU cores the training process uses. This is a workload limit, not a guarantee about temperature or hardware.">
          CPU threads
          <select value={settings.cpuThreads ?? 2} onChange={(e) => set('cpuThreads', Number(e.target.value))}>
            <option value={1}>1 — lightest</option>
            <option value={2}>2 — balanced</option>
            <option value={4}>4 — faster, more CPU</option>
          </select>
          <small>Training workload limit</small>
        </label>
        <label>Optimizer
          <select value={settings.optimizer} onChange={(e) => set('optimizer', e.target.value)}>
            <option value="adam">Adam (recommended)</option>
            <option value="sgd">SGD</option>
          </select>
        </label>
        <label title="Adjusts the learning rate after each epoch">
          LR schedule
          <select value={settings.lrSchedule ?? 'none'} onChange={(e) => set('lrSchedule', e.target.value)}>
            <option value="none">None</option>
            <option value="cosine">Cosine decay</option>
            <option value="step">Step decay (×0.1)</option>
          </select>
        </label>
      </div>

      <label className="tp-toggle" title={isImageDataset ? 'Random flips/rotations/brightness on YOUR training images — the single best fix for overfitting small datasets' : 'Only applies to your own image datasets (custom:…) — there is nothing to flip in a spreadsheet'}>
        <input type="checkbox" checked={!!settings.augment} disabled={!isImageDataset} onChange={(e) => set('augment', e.target.checked)} />
        🔄 <strong>Augment my images</strong>{!isImageDataset && <span className="hint" style={{ display: 'inline', marginLeft: 6 }}>custom image datasets only</span>}
      </label>
      <label className="tp-toggle" title={isCsvDataset
        ? 'Keep going from this spreadsheet model\'s own saved weights instead of starting from scratch'
        : 'Keep going from the last saved weights (model.pt) instead of starting from scratch — trains faster and builds on what it already learned'}>
        <input type="checkbox" checked={!!settings.resume} onChange={(e) => set('resume', e.target.checked)} />
        ⏯ <strong>Resume from saved weights</strong>
      </label>

      <button className="check-btn" onClick={checkModel} disabled={checking || training || !backendOnline} title="Build the model and run one dummy forward pass — catches broken layer orders before you spend time training">
        {checking ? '⏳ Checking…' : '🧪 Check model first'}
      </button>

      <button className="train-btn" onClick={onTrain} disabled={training}>
        {training ? '⏳ Training…' : '▶ Train Model'}
      </button>

      <p className="hint" style={{ marginTop: 8 }}>
        {backendOnline ? '✅ Python backend connected — real training on this PC' : '⚠️ Backend offline — demo mode (simulated training). Start: cd backend && python main.py'}
      </p>
    </div>
  )
}
