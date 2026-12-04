// Tensor shape simulation — mirrors backend/app/shapes.py (runs fully offline).
import { LayerNode } from './types'
// Single source of truth for built-in datasets — shared/dataset_meta.json,
// consumed by the backend too (backend/app/shapes.py). Do not edit here.
import SHARED_META from '../../../shared/dataset_meta.json'

export interface ShapeStep {
  index: number
  type: string
  label: string
  inShape: string
  outShape: string
}

export interface DatasetMeta {
  inChannels: number
  inputSize: number
  numClasses: number
  shape: [number, number, number]
}

export function datasetMeta(name: string): DatasetMeta {
  const n = (name || 'mnist').toLowerCase()
  if (n.startsWith('custom:')) return { inChannels: 3, inputSize: 64, numClasses: 10, shape: [64, 64, 3] }
  if (n.startsWith('csv:')) return { inChannels: 1, inputSize: 0, numClasses: 10, shape: [1, 1, 1] }
  const key = (['cifar10', 'fashion', 'mnist'] as const).find(k => n.startsWith(k)) ?? 'mnist'
  const m = (SHARED_META as Record<string, { in_channels: number; input_size: number; num_classes: number; shape: number[] }>)[key]
  return { inChannels: m.in_channels, inputSize: m.input_size, numClasses: m.num_classes, shape: m.shape as [number, number, number] }
}

export function simulateShapes(layers: LayerNode[], meta: DatasetMeta): ShapeStep[] {
  let spatial = meta.inputSize
  let channels = meta.inChannels
  let flat: number | null = null
  const out: ShapeStep[] = []
  for (const layer of layers) {
    const p = layer.params
    const rec: ShapeStep = { index: out.length, type: layer.type, label: layer.label, inShape: '', outShape: '' }
    if (layer.type === 'conv2d') {
      const k = Number(p.kernel ?? 3), s = Number(p.stride ?? 1), pad = Number(p.padding ?? 1)
      const f = Number(p.filters ?? 32)
      const ns = Math.floor((spatial + 2 * pad - k) / s) + 1
      rec.inShape = `${spatial}×${spatial}×${channels}`
      rec.outShape = `${ns}×${ns}×${f}`
      spatial = ns; channels = f
    } else if (layer.type === 'activation') {
      rec.inShape = flat !== null ? String(flat) : `${spatial}×${spatial}×${channels}`
      rec.outShape = rec.inShape
    } else if (layer.type === 'maxpool') {
      const size = Number(p.size ?? 2), stride = Number(p.stride ?? 2)
      const ns = Math.floor((spatial - size) / stride) + 1
      rec.inShape = `${spatial}×${spatial}×${channels}`
      rec.outShape = `${ns}×${ns}×${channels}`
      spatial = ns
    } else if (layer.type === 'gap') {
      if (flat !== null) {
        // Nothing left to pool once the grid became a list — display-only here.
        rec.inShape = String(flat)
        rec.outShape = String(flat)
      } else {
        // Global Average Pooling: the grid collapses to 1×1, channels unchanged.
        rec.inShape = `${spatial}×${spatial}×${channels}`
        rec.outShape = `1×1×${channels}`
        spatial = 1
      }
    } else if (layer.type === 'seblock') {
      rec.inShape = flat !== null ? String(flat) : `${spatial}×${spatial}×${channels}`
      rec.outShape = rec.inShape
    } else if (layer.type === 'globalmaxpool') {
      if (flat !== null) {
        rec.inShape = String(flat); rec.outShape = String(flat)
      } else {
        rec.inShape = `${spatial}×${spatial}×${channels}`
        rec.outShape = `1×1×${channels}`
        spatial = 1
      }
    } else if (layer.type === 'pad') {
      const size = Number(p.size ?? 1)
      if (flat !== null) {
        rec.inShape = String(flat); rec.outShape = String(flat)
      } else {
        const ns = spatial + 2 * size
        rec.inShape = `${spatial}×${spatial}×${channels}`
        rec.outShape = `${ns}×${ns}×${channels}`
        spatial = ns
      }
    } else if (layer.type === 'upsample') {
      const scale = Number(p.scale ?? 2)
      if (flat !== null) {
        rec.inShape = String(flat); rec.outShape = String(flat)
      } else {
        const ns = Math.floor(spatial * scale + 1e-9)
        rec.inShape = `${spatial}×${spatial}×${channels}`
        rec.outShape = `${ns}×${ns}×${channels}`
        spatial = ns
      }
    } else if (layer.type === 'convtranspose') {
      const f = Number(p.filters ?? 32), k = Number(p.kernel ?? 3)
      const st = Number(p.stride ?? 2), pad = Number(p.padding ?? 1)
      const ns = Math.max(1, (spatial - 1) * st - 2 * pad + k)
      rec.inShape = `${spatial}×${spatial}×${channels}`
      rec.outShape = `${ns}×${ns}×${f}`
      spatial = ns; channels = f
    } else if (layer.type === 'pixelshuffle') {
      const r = Number(p.scale ?? 2)
      rec.inShape = `${spatial}×${spatial}×${channels}`
      if (channels % (r * r) === 0) {
        rec.outShape = `${spatial * r}×${spatial * r}×${channels / (r * r)}`
        channels = channels / (r * r); spatial = spatial * r
      } else {
        rec.outShape = 'needs a divisible channel count'
      }
    } else if (layer.type === 'adaptivepool') {
      const size = Number(p.size ?? 4)
      if (flat !== null) {
        rec.inShape = String(flat); rec.outShape = String(flat)
      } else {
        rec.inShape = `${spatial}×${spatial}×${channels}`
        rec.outShape = `${size}×${size}×${channels}`
        spatial = size
      }
    } else if (layer.type === 'groupnorm') {
      rec.inShape = flat !== null ? String(flat) : `${spatial}×${spatial}×${channels}`
      rec.outShape = rec.inShape
    } else if (layer.type === 'alphadropout' || layer.type === 'gaussnoise') {
      rec.inShape = flat !== null ? String(flat) : `${spatial}×${spatial}×${channels}`
      rec.outShape = rec.inShape
    } else if (layer.type === 'bottleneck') {
      const f = Number(p.filters ?? 32), st = Number(p.stride ?? 1)
      const ns = Math.floor((spatial - 1) / st) + 1
      rec.inShape = `${spatial}×${spatial}×${channels}`
      rec.outShape = `${ns}×${ns}×${f * 4}`
      spatial = ns; channels = f * 4
    } else if (layer.type === 'invertedresidual') {
      const f = Number(p.filters ?? 32), st = Number(p.stride ?? 1)
      const ns = Math.floor((spatial - 1) / st) + 1
      rec.inShape = `${spatial}×${spatial}×${channels}`
      rec.outShape = `${ns}×${ns}×${f}`
      spatial = ns; channels = f
    } else if (layer.type === 'spatialattention') {
      // below a Flatten there is no grid left to mask, so report the list
      rec.inShape = flat !== null ? String(flat) : `${spatial}×${spatial}×${channels}`
      rec.outShape = rec.inShape
    } else if (layer.type === 'resblock') {
      const f = Number(p.filters ?? 32), stride = Number(p.stride ?? 1)
      const ns = Math.floor((spatial - 1) / stride) + 1
      rec.inShape = `${spatial}×${spatial}×${channels}`
      rec.outShape = `${ns}×${ns}×${f}`
      spatial = ns; channels = f
    } else if (layer.type === 'avgpool') {
      const size = Number(p.size ?? 2), stride = Number(p.stride ?? 2)
      const ns = Math.floor((spatial - size) / stride) + 1
      rec.inShape = `${spatial}×${spatial}×${channels}`
      rec.outShape = `${ns}×${ns}×${channels}`
      spatial = ns
    } else if (layer.type === 'dropout2d') {
      rec.inShape = flat !== null ? String(flat) : `${spatial}×${spatial}×${channels}`
      rec.outShape = rec.inShape
    } else if (layer.type === 'start' || layer.type === 'end' || layer.type === 'note') {
      rec.inShape = '·'
      rec.outShape = '·'
    } else if (layer.type === 'batchnorm') {
      rec.inShape = flat !== null ? String(flat) : `${spatial}×${spatial}×${channels}`
      rec.outShape = rec.inShape
    } else if (layer.type === 'dropout') {
      rec.inShape = flat !== null ? String(flat) : `${spatial}×${spatial}×${channels}`
      rec.outShape = rec.inShape
    } else if (layer.type === 'flatten') {
      flat = channels * spatial * spatial
      rec.inShape = `${spatial}×${spatial}×${channels}`
      rec.outShape = String(flat)
    } else if (layer.type === 'dense') {
      if (flat === null) flat = channels * spatial * spatial
      const units = Number(p.units ?? 128)
      rec.inShape = String(flat)
      rec.outShape = String(units)
      flat = units
    }
    out.push(rec)
  }
  return out
}
