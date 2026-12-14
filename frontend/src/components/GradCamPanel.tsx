import { useState } from 'react'
import { LayerNode } from '../lib/types'

interface Props {
  layers: LayerNode[]
  dataset: string
  backendOnline: boolean
}

interface CamResult {
  overlay: string
  heatmap: string
  usedSample: boolean
  prediction: { index: number; name: string; confidence: number }
  note: string
}

export default function GradCamPanel({ layers, dataset, backendOnline }: Props) {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [result, setResult] = useState<CamResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const pick = (f: File | null) => {
    setResult(null)
    if (preview) URL.revokeObjectURL(preview)
    if (f && f.size > 25 * 1024 * 1024) {
      setFile(null)
      setPreview(null)
      setError('Choose an image no larger than 25 MB.')
      return
    }
    setFile(f)
    setError('')
    setPreview(f ? URL.createObjectURL(f) : null)
  }

  const run = async () => {
    if (!backendOnline) { setError('Grad-CAM needs the Python backend (it replays your trained network on this PC).'); return }
    setLoading(true)
    setError('')
    setResult(null)
    try {
      const form = new FormData()
      form.append('layers', JSON.stringify(layers))
      form.append('dataset', dataset)
      if (file) form.append('file', file)
      const res = await fetch('/api/gradcam', { method: 'POST', body: form })
      const data = await res.json().catch(() => null)
      if (!res.ok) throw new Error(data?.detail ?? `Grad-CAM failed (${res.status})`)
      setResult(data)
    } catch (e: any) {
      setError(String(e?.message ?? e))
    } finally {
      setLoading(false)
    }
  }

  // Anything that owns filters looking at a grid of pixels will do for Grad-CAM.
  const CONV_LIKE = ['conv2d', 'resblock', 'bottleneck', 'invertedresidual', 'convtranspose']
  const hasConv = layers.some((l) => CONV_LIKE.includes(l.type))

  return (
    <div className="panel gradcam">
      <h3>🔥 Grad-CAM <span style={{ fontWeight: 400, color: 'var(--ink-3)' }}>— what your CNN actually looks at</span></h3>
      <p className="hint" style={{ marginBottom: 8 }}>
        Highlights the pixels that drove the decision. Needs trained weights + a Conv2D or Residual block. Uploaded images are limited to 25 MB and 40 megapixels.{' '}
        {dataset.startsWith('custom:') ? 'Leave the image empty to use a sample from your dataset.' : 'Built-in datasets can’t be sampled — upload any image instead.'}
      </p>

      <div className="gradcam-controls">
        <input
          type="file"
          accept="image/*"
          hidden
          id="gradcam-file"
          onChange={(e) => {
            pick(e.currentTarget.files?.[0] ?? null)
            e.currentTarget.value = ''
          }}
        />
        <label htmlFor="gradcam-file" className="gradcam-pick">{file ? `📷 ${file.name}` : '📷 Choose an image…'}</label>
        {file && <button className="reset-link" onClick={() => pick(null)}>✕ clear</button>}
        <button className="gradcam-run" onClick={run} disabled={loading || !hasConv}>
          {loading ? '⏳ Looking…' : '🔥 Show me'}
        </button>
      </div>
      {!hasConv && <p className="hint" style={{ marginTop: 6 }}>This architecture has no convolutions — Grad-CAM needs filters, not fully-connected layers.</p>}

      {preview && !result && (
        <img className="gradcam-img" src={preview} alt="Your uploaded image" />
      )}
      {error && <div className="agent-error" role="alert" style={{ marginTop: 8 }}>{error}</div>}

      {result && (
        <div className="gradcam-result">
          <div className="gradcam-pair">
            <figure>
              <img className="gradcam-img" src={`data:image/png;base64,${result.overlay}`} alt="Grad-CAM overlay — warm areas drove the decision" />
              <figcaption>Overlay {result.usedSample ? '(dataset sample)' : '(your image)'}</figcaption>
            </figure>
            <figure>
              <img className="gradcam-img" src={`data:image/png;base64,${result.heatmap}`} alt="Raw Grad-CAM heatmap" />
              <figcaption>Heatmap</figcaption>
            </figure>
          </div>
          <div className="gradcam-pred">
            Judged as <strong>{result.prediction.name}</strong> · {(result.prediction.confidence * 100).toFixed(0)}% confident
          </div>
          <p className="hint">{result.note}</p>
        </div>
      )}
    </div>
  )
}
