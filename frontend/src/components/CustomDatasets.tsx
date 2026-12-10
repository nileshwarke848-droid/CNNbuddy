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
  const [localConsent, setLocalConsent] = useState(false)

  const post = async (url: string, form: FormData) => {
    const res = await fetch(url, { method: 'POST', body: form })
    const data = await res.json()
    if (!res.ok) throw new Error(data?.detail || 'Upload failed')
    return data
  }

  const doUpload = async (kind: 'zip' | 'folder' | 'csv', fileList: FileList | null) => {
    setError('')
    if (!localConsent) { setError('Please confirm that you own or have permission to use these files and authorize importing them to this PC.'); return }
    if (!fileList || fileList.length === 0) return
    if (kind !== 'folder' && fileList.length > 1) { setError('Pick one file for this option.'); return }
    let dsName = name.trim()
    if (!dsName) {
      dsName = kind === 'folder'
        ? (fileList[0].webkitRelativePath || 'dataset').split('/')[0]
        : fileList[0].name.replace(/\.(zip|csv|xlsx)$/i, '')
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
      setLocalConsent(false)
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
      <label className="tp-toggle" style={{ display: 'block', margin: '10px 0' }}>
        <input type="checkbox" checked={localConsent} onChange={(e) => setLocalConsent(e.target.checked)} />
        I have permission to use these files and authorize CNNbuddy to import a local copy for training on this PC.
      </label>
      <div className="ds-uploads">
        <label className="ds-btn">
          📦 Images ZIP
          <input type="file" accept=".zip,application/zip" hidden disabled={busy}
                 onChange={(e) => doUpload('zip', e.target.files)} />
        </label>
        <label className="ds-btn">
          🗂️ Image folder
          <input type="file" {...{ webkitdirectory: 'true' }} multiple hidden disabled={busy}
                 accept=".jpg,.jpeg,.png,.bmp,.webp,.tif,.tiff,.gif,.heic,.heif"
                 onChange={(e) => doUpload('folder', e.target.files)} />
        </label>
        <label className="ds-btn">
          📄 CSV / Excel file
          <input type="file" accept=".csv,.xlsx,text/csv,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" hidden disabled={busy}
                 onChange={(e) => doUpload('csv', e.target.files)} />
        </label>
      </div>
      <p className="ds-hint">Images: one subfolder per class (cats/, dogs/…). ZIP or folder imports are limited to 512 MB per dataset. Accepted pictures: JPG, PNG, BMP, WEBP, TIFF and GIF (an animated GIF is read as its first frame), plus iPhone HEIC when the free pillow-heif plugin is installed — CNNbuddy names the plugin if it is missing. Spreadsheets: .csv or .xlsx (the first sheet is read; dates stay text, formulas use their last saved value; old .xls: Save As → .csv). Header row required, and you pick the answer column in the Train panel (the last column is the default guess). Files are imported locally, not sent to a cloud service.</p>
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
