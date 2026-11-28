// Tensor shape simulation — mirrors backend/app/shapes.py (runs fully offline).
import { LayerNode } from './types'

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
  if (n.startsWith('cifar10')) return { inChannels: 3, inputSize: 32, numClasses: 10, shape: [32, 32, 3] }
  if (n.startsWith('custom:')) return { inChannels: 3, inputSize: 64, numClasses: 10, shape: [64, 64, 3] }
  if (n.startsWith('csv:')) return { inChannels: 1, inputSize: 0, numClasses: 10, shape: [1, 1, 1] }
  return { inChannels: 1, inputSize: 28, numClasses: 10, shape: [28, 28, 1] }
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
      rec.inShape = spatial > 0 ? `${spatial}×${spatial}×${channels}` : String(flat ?? 0)
      rec.outShape = rec.inShape
    } else if (layer.type === 'maxpool') {
      const size = Number(p.size ?? 2), stride = Number(p.stride ?? 2)
      const ns = Math.floor((spatial - size) / stride) + 1
      rec.inShape = `${spatial}×${spatial}×${channels}`
      rec.outShape = `${ns}×${ns}×${channels}`
      spatial = ns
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
      rec.inShape = spatial > 0 ? `${spatial}×${spatial}×${channels}` : String(flat ?? 0)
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
