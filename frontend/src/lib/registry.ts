// My Models — a localStorage registry of saved CNN architectures.
// Everything stays on this PC; projects are also exportable as .json.
import { LayerNode, uid } from './types'
import { simulateShapes, datasetMeta } from './simulate'

const REGISTRY_KEY = 'cnnbuddy.registry'

export interface SavedModel {
  id: string
  name: string
  icon: string
  createdAt: number
  layers: LayerNode[]
  dataset: string
  note?: string
  version?: number
}

export function loadRegistry(): SavedModel[] {
  try {
    const raw = localStorage.getItem(REGISTRY_KEY)
    if (!raw) return []
    const arr = JSON.parse(raw)
    if (!Array.isArray(arr)) return []
    return arr.filter((m) => m && Array.isArray(m.layers))
  } catch {
    return []
  }
}

export function saveToRegistry(name: string, layers: LayerNode[], dataset: string, note?: string): SavedModel {
  const clean = layers.map((l) => ({ ...l, params: { ...l.params } }))
  const version = loadRegistry().filter((m) => m.name === (name.trim() || 'Untitled model')).length + 1
  const entry: SavedModel = {
    id: uid(),
    name: name.trim() || 'Untitled model',
    icon: iconFor(layers),
    createdAt: Date.now(),
    layers: clean,
    dataset,
    note,
    version,
  }
  const all = [entry, ...loadRegistry()]
  try { localStorage.setItem(REGISTRY_KEY, JSON.stringify(all)) } catch {}
  return entry
}

export function deleteFromRegistry(id: string) {
  try {
    localStorage.setItem(REGISTRY_KEY, JSON.stringify(loadRegistry().filter((m) => m.id !== id)))
  } catch {}
}

export function renameInRegistry(id: string, name: string) {
  try {
    localStorage.setItem(
      REGISTRY_KEY,
      JSON.stringify(loadRegistry().map((m) => (m.id === id ? { ...m, name: name.trim() || m.name } : m)))
    )
  } catch {}
}

/** Fresh ids so loading the same model twice never collides on canvas. */
export function cloneLayers(layers: LayerNode[]): LayerNode[] {
  return layers.map((l) => ({ ...l, id: uid(), params: { ...l.params } }))
}

const ICONS: Record<string, string> = {
  conv2d: '🔍',
  activation: '⚡',
  maxpool: '🔎',
  avgpool: '🕳️',
  batchnorm: '📏',
  dropout: '🎲',
  dropout2d: '🌫️',
  flatten: '📏',
  dense: '🧠',
}

function iconFor(layers: LayerNode[]): string {
  const convs = layers.filter((l) => l.type === 'conv2d').length
  const filterSet = new Set(layers.filter((l) => l.type === 'conv2d').map((l) => Number(l.params.filters ?? 0)))
  if (convs === 0) return '🔗' // pure MLP
  if (filterSet.size >= 3) return '🌊'
  return convs >= 6 ? '🏛️' : convs >= 3 ? '🧱' : '🌱'
}

/** Estimate trainable parameter count by replaying the shape simulation. */
export function estimateParams(layers: LayerNode[], dataset = 'mnist'): number | null {
  try {
    const meta = datasetMeta(dataset)
    const trainable = layers.filter((l) => l.type !== 'start' && l.type !== 'end' && l.type !== 'note')
    const steps = simulateShapes(trainable, meta)
    let total = 0
    let channels = meta.inChannels
    let spatial = meta.inputSize
    let flat: number | null = null

    for (let i = 0; i < trainable.length; i++) {
      const l = trainable[i]
      const p = l.params
      if (l.type === 'conv2d') {
        const f = Number(p.filters ?? 32)
        const k = Number(p.kernel ?? 3)
        const groups = Math.max(1, Number(p.groups ?? 1))
        total += f * ((channels * k * k) / groups) + f
      } else if (l.type === 'seblock') {
        const reduction = Math.max(2, Number(p.reduction ?? 8))
        const hidden = Math.max(2, Math.floor(channels / reduction))
        total += channels * hidden + hidden + hidden * channels + channels
      } else if (l.type === 'resblock') {
        const f = Number(p.filters ?? 32)
        total += f * (channels * 9) + f * 2        // conv1 (no bias) + bn1
        total += f * (f * 9) + f * 2               // conv2 (no bias) + bn2
        if (channels !== f) total += channels * f + f * 2  // 1×1 downsample + bn
      } else if (l.type === 'dense') {
        const units = Number(p.units ?? 128)
        const inN = flat ?? channels * spatial * spatial
        total += inN * units + units
      } else if (l.type === 'batchnorm') {
        total += (flat ?? channels) * 2
      }
      const out = steps[i]?.outShape ?? ''
      const m = out.split('×')
      if (flat === null && m.length === 3) {
        spatial = Number(m[0]); channels = Number(m[2])
      } else if (!isNaN(Number(out))) {
        flat = Number(out)
      }
      if (l.type === 'flatten') flat = channels * spatial * spatial
    }
    return Math.round(total)
  } catch {
    return null
  }
}

/** Whole-model sanity checklist — shows what training will hit, honestly. */
export function modelVerdict(layers: LayerNode[]): { ok: boolean; issues: string[] } {
  const trainable = layers.filter((l) => l.type !== 'start' && l.type !== 'end' && l.type !== 'note')
  const issues: string[] = []
  const types = trainable.map((l) => l.type)
  const last = trainable[trainable.length - 1]

  if (trainable.length === 0) issues.push('Nothing to train yet — add at least one Conv2D or Dense block.')
  if (trainable.length > 0 && !types.includes('dense')) issues.push('No Dense layer — the model has no classifier head. One will be appended automatically at train time.')
  if (last && (last.type === 'maxpool' || last.type === 'avgpool')) issues.push('Ends in a pooling layer — features shrink right before the guess. Usually you want Flatten → Dense at the end.')
  if (types.includes('dense') && types.includes('flatten')) {
    const firstDense = types.findIndex((t) => t === 'dense')
    if (types.slice(0, firstDense).includes('flatten') === false && !types.slice(0, firstDense).includes('gap') && firstDense > 0 && types.slice(0, firstDense).some((t) => ['conv2d', 'maxpool', 'avgpool', 'batchnorm'].includes(t))) {
      issues.push('A Dense layer appears before Flatten — Flatten is auto-inserted at train time, but adding one yourself keeps the shape story clear.')
    }
  }
  if (trainable.length > 30) issues.push(`${trainable.length} layers is deep for CPU — expect slow epochs. Consider a smaller stack.`)
  const hasConv = types.includes('conv2d')
  if (!hasConv && trainable.length > 0) issues.push('No convolutions — this is an MLP. That trains fine, and for raw CSVs it is the right choice.')
  return { ok: issues.length === 0, issues }
}

export function formatParams(n: number | null): string {
  if (n === null) return '—'
  if (n >= 1_000_000) return `${(n / 1e6).toFixed(2)}M`
  if (n >= 1_000) return `${Math.round(n / 1_000)}K`
  return String(n)
}

/** One row of a side-by-side model diff. */
export interface LayerDiff {
  index: number
  kind: 'same' | 'changed' | 'added' | 'removed'
  label: string
  detail?: string
}

const layerSignature = (l: LayerNode) =>
  `${l.type}|${l.label}|${JSON.stringify(Object.keys(l.params).sort().map((k) => [k, String(l.params[k])]))}`

/**
 * Positional diff of two saved models. Compares layer-by-layer; "changed"
 * means same position but different type/label/params. Honest and simple —
 * not a graph-edit distance.
 */
export function diffModels(before: LayerNode[], after: LayerNode[]): { rows: LayerDiff[]; changed: number } {
  const rows: LayerDiff[] = []
  const n = Math.max(before.length, after.length)
  for (let i = 0; i < n; i++) {
    const a = before[i]
    const b = after[i]
    if (a && !b) {
      rows.push({ index: i, kind: 'removed', label: `${a.label} (${a.type})` })
      continue
    }
    if (!a && b) {
      rows.push({ index: i, kind: 'added', label: `${b.label} (${b.type})` })
      continue
    }
    if (a && b) {
      if (layerSignature(a) === layerSignature(b)) {
        rows.push({ index: i, kind: 'same', label: `${b.label}` })
      } else {
        const diffs = Object.keys({ ...a.params, ...b.params })
          .filter((k) => String(a.params[k] ?? '∅') !== String(b.params[k] ?? '∅'))
          .map((k) => `${k}: ${String(a.params[k] ?? '—')} → ${String(b.params[k] ?? '—')}`)
        if (a.type !== b.type || a.label !== b.label) diffs.unshift(`${a.type}/${a.label} → ${b.type}/${b.label}`)
        rows.push({ index: i, kind: 'changed', label: b.label, detail: diffs.join(' · ') })
      }
    }
  }
  return { rows, changed: rows.filter((r) => r.kind !== 'same').length }
}
