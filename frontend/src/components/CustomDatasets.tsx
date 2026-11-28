import { useState } from 'react'

export interface CustomDataset {
  id: string
  name: string
  kind: 'images' | 'csv' | 'builtin'
  desc: string
  classes?: string[]
  counts?: Record<string, number>
  total?: number
}

interface Props {
  datasets: CustomDataset[]
  selected: string
  onSelect: (id: string) => void
  onUploaded: (id: string) => void
  onDelete: (kind: string, name: string) => void
  backendOnline: boolean
}

export default function CustomDatasets({ datasets, selected, onSelect, onUploaded, onDelete, backendOnline }: Props) {
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const post = async (url: string, form: FormData) => {
    const res = await fetch(url, { method: 'POST', body: form })
    const data = await res.json()
    if (!res.ok) throw new Error(data?.detail || 'Upload failed')
    return data
  }

  const doUpload = async (kind: 'zip' | 'folder' | 'csv', fileList: FileList | null) => {
    setError('')
    if (!fileList || fileList.length === 0) return
    if (kind !== 'folder' && fileList.length > 1) { setError('Pick one file for this option.'); return }
    let dsName = name.trim()
    if (!dsName) {
      dsName = kind === 'folder'
        ? (fileList[0].webkitRelativePath || 'dataset').split('/')[0]
        : fileList[0].name.replace(/\.(zip|csv)$/i, '')
    }
    const form = new FormData()
    form.append('name', dsName)
    const url = kind === 'zip' ? '/api/datasets/upload-zip'
      : kind === 'csv' ? '/api/datasets/upload-csv'
      : '/api/datasets/upload-images'
    if (kind === 'folder') {
      const paths: string[] = []
      Array.from(fileList).forEach((f) => { form.append('files', f); paths.push(f.webkitRelativePath || f.name) })
      form.append('paths', JSON.stringify(paths))
    } else {
      form.append('file', fileList[0])
    }
    setBusy(true)
    try {
      const data = await post(url, form)
      setName('')
      onUploaded(data.id)
    } catch (e: any) {
      setError(e?.message || 'Upload failed')
    } finally {
      setBusy(false)
    }
  }

  const images = datasets.filter((d) => d.kind === 'images')
  const csvs = datasets.filter((d) => d.kind === 'csv')
  const all = [...images, ...csvs]

  if (!backendOnline) {
    return (
      <div className="ds-box">
        <div className="ds-title">📁 My Datasets</div>
        <p className="hint">Start the Python backend to upload your own files (images ZIP, image folder, or CSV).</p>
      </div>
    )
  }

  return (
    <div className="ds-box">
      <div className="ds-title">📁 My Datasets <small>(stays on this PC)</small></div>

      <input
        className="ds-name"
        placeholder="Dataset name (optional)"
        value={name}
        onChange={(e) => setName(e.target.value)}
      />
      <div className="ds-uploads">
        <label className="ds-btn">
          📦 Images ZIP
          <input type="file" accept=".zip,application/zip" hidden disabled={busy}
                 onChange={(e) => doUpload('zip', e.target.files)} />
        </label>
        <label className="ds-btn">
          🗂️ Image folder
          <input type="file" {...{ webkitdirectory: 'true' }} multiple hidden disabled={busy}
                 onChange={(e) => doUpload('folder', e.target.files)} />
        </label>
        <label className="ds-btn">
          📄 CSV file
          <input type="file" accept=".csv,text/csv" hidden disabled={busy}
                 onChange={(e) => doUpload('csv', e.target.files)} />
        </label>
      </div>
      <p className="ds-hint">Images: one subfolder per class (cats/, dogs/…). CSV: header row, label in the last column.</p>
      {busy && <p className="ds-hint">⏳ Uploading…</p>}
      {error && <p className="ds-error">{error}</p>}

      {all.length > 0 && (
        <div className="ds-list">
          {all.map((d) => (
            <div key={d.id} className={`ds-item ${selected === d.id ? 'active' : ''}`}>
              <button className="ds-pick" onClick={() => onSelect(d.id)}>
                <span className="ds-kind">{d.kind === 'csv' ? '📄' : '🖼️'}</span>
                <span className="ds-meta">
                  <span className="ds-name-text">{d.name}</span>
                  <span className="ds-desc">{d.desc}</span>
                </span>
              </button>
              <button className="ds-del" title="Delete dataset" onClick={() => onDelete(d.kind, d.name)}>×</button>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
