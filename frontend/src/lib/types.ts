import { datasetMeta, simulateShapes } from './simulate'
import { familyColor } from './families'

export type LayerType =
  | 'conv2d'
  | 'activation'
  | 'maxpool'
  | 'avgpool'
  | 'batchnorm'
  | 'dropout'
  | 'dropout2d'
  | 'flatten'
  | 'dense'
  | 'resblock'
  | 'gap'
  | 'seblock'
  /* the 2026 block batch — all wired end to end (canvas, shapes, training, export) */
  | 'bottleneck'
  | 'invertedresidual'
  | 'spatialattention'
  | 'pad'
  | 'upsample'
  | 'convtranspose'
  | 'pixelshuffle'
  | 'globalmaxpool'
  | 'adaptivepool'
  | 'groupnorm'
  | 'alphadropout'
  | 'gaussnoise'
  | 'start'
  | 'end'
  | 'note'

export interface LayerNode {
  id: string
  type: LayerType
  label: string
  params: Record<string, number | string>
}

export interface TrainSettings {
  dataset: string
  epochs: number
  batchSize: number
  learningRate: number
  optimizer: string
  augment?: boolean   // flip/rotate/jitter on the training split (custom image datasets)
  resume?: boolean    // continue from the saved model.pt instead of starting fresh
  lrSchedule?: 'none' | 'cosine' | 'step'
  cpuThreads?: number
  /* Spreadsheet (csv:) datasets only: which column holds the answer, and whether
     that answer is a named group or a number to estimate. 'auto' lets CNNbuddy
     look at the column and decide, then tell you what it decided. */
  labelColumn?: string
  tableTask?: 'auto' | 'category' | 'number'
}

export interface TrainPoint {
  epoch: number
  loss: number
  /* accuracy is 0/absent for number-estimating (regression) runs — those report
     `error` and `valLoss`, which are average mistakes in the column's own units. */
  accuracy: number
  valLoss?: number
  valAccuracy?: number
  learningRate?: number
  error?: number
  metric?: 'accuracy' | 'mae'
}

export const LAYER_META: Record<
  LayerType,
  { label: string; icon: string; color: string; desc: string; defaults: Record<string, number | string> }
> = {
  conv2d: {
    label: 'Conv2D',
    icon: '🔍',
    color: familyColor('conv2d'),
    desc: 'Magnifying glass — scans for edges & patterns',
    defaults: { filters: 32, kernel: 3, stride: 1, padding: 1 }
  },
  activation: {
    label: 'Activation',
    icon: '⚡',
    color: familyColor('activation'),
    desc: 'Gatekeeper — decides what matters',
    defaults: { kind: 'relu' }
  },
  maxpool: {
    label: 'MaxPool',
    icon: '🔽',
    color: familyColor('maxpool'),
    desc: 'Shrinks the image, keeps strongest signals',
    defaults: { size: 2, stride: 2 }
  },
  batchnorm: {
    label: 'BatchNorm',
    icon: '🧹',
    color: familyColor('batchnorm'),
    desc: 'Tidies numbers so training is stable',
    defaults: {}
  },
  dropout: {
    label: 'Dropout',
    icon: '🎲',
    color: familyColor('dropout'),
    desc: 'Randomly turns off neurons to prevent memorizing',
    defaults: { rate: 0.3 }
  },
  flatten: {
    label: 'Flatten',
    icon: '📏',
    color: familyColor('flatten'),
    desc: 'Unrolls the image into a single list',
    defaults: {}
  },
  dense: {
    label: 'Dense',
    icon: '🧠',
    color: familyColor('dense'),
    desc: 'Decision maker — makes the final guess',
    defaults: { units: 128 }
  },
  avgpool: {
    label: 'AvgPool',
    icon: '🕳️',
    color: familyColor('avgpool'),
    desc: 'Averages each window — smoother than MaxPool',
    defaults: { size: 2, stride: 2 }
  },
  dropout2d: {
    label: 'Dropout2D',
    icon: '🌫️',
    color: familyColor('dropout2d'),
    desc: 'Drops whole feature maps — pairs with Conv stacks',
    defaults: { rate: 0.25 }
  },
  resblock: {
    label: 'Residual Block',
    icon: '🧬',
    color: familyColor('resblock'),
    desc: 'Skip connection — learns a correction, not the whole picture',
    defaults: { filters: 32, stride: 1 }
  },
  gap: {
    label: 'Global Avg Pool',
    icon: '🌐',
    color: familyColor('gap'),
    desc: 'Squeezes each feature map to one number — the Dense after it needs only `channels` inputs, which keeps photo models under the parameter limit',
    defaults: {}
  },
  seblock: {
    label: 'SE Block',
    icon: '🎚️',
    color: familyColor('seblock'),
    desc: 'Channel attention: a tiny gate scores each feature map 0–1 and turns it up or down. Cheap in parameters, usually worth real accuracy',
    defaults: { reduction: 8 }
  },
  bottleneck: {
    label: 'Bottleneck',
    icon: '🍾',
    color: familyColor('bottleneck'),
    desc: 'ResNet workhorse — squeeze to fewer channels, look 3×3, expand to four times, then add the input back',
    defaults: { filters: 16, stride: 1 }
  },
  invertedresidual: {
    label: 'Inverted Residual',
    icon: '🔁',
    color: familyColor('invertedresidual'),
    desc: 'MobileNetV2 block — widen, look at each channel on its own, then squeeze back down',
    defaults: { filters: 32, stride: 1, expand: 4 }
  },
  spatialattention: {
    label: 'Spatial Attention',
    icon: '🎯',
    color: familyColor('spatialattention'),
    desc: 'Where to look — one 0-1 mask per picture, so important places stand out',
    defaults: { kernel: 7 }
  },
  pad: {
    label: 'Pad',
    icon: '🖼️',
    color: familyColor('pad'),
    desc: 'Adds a border so a Conv can keep the picture the same size',
    defaults: { size: 1, kind: 'zero' }
  },
  upsample: {
    label: 'Resize',
    icon: '🔎',
    color: familyColor('upsample'),
    desc: 'Makes the picture bigger (or smaller) without learning — nearest copies pixels, bilinear blends them',
    defaults: { scale: 2, mode: 'bilinear' }
  },
  convtranspose: {
    label: 'Upsample Conv',
    icon: '🖨️',
    color: familyColor('convtranspose'),
    desc: 'Learned growing — each pixel becomes a small patch, so the network decides what the extra detail is',
    defaults: { filters: 32, kernel: 4, stride: 2, padding: 1 }
  },
  pixelshuffle: {
    label: 'Pixel Shuffle',
    icon: '🧩',
    color: familyColor('pixelshuffle'),
    desc: 'Turns channels into pixels — a bigger picture with no blur, and no extra learning',
    defaults: { scale: 2 }
  },
  globalmaxpool: {
    label: 'Global Max Pool',
    icon: '🏆',
    color: familyColor('globalmaxpool'),
    desc: 'Keeps the single strongest value from each feature map, then the result is already a list',
    defaults: {}
  },
  adaptivepool: {
    label: 'Pool to size',
    icon: '📐',
    color: familyColor('adaptivepool'),
    desc: 'Shrinks to exactly the size you ask for, whatever came in',
    defaults: { size: 4, kind: 'avg' }
  },
  groupnorm: {
    label: 'GroupNorm',
    icon: '🧮',
    color: familyColor('groupnorm'),
    desc: 'Like BatchNorm, but it normalises a few channels at a time — steadier with tiny batches',
    defaults: { groups: 4 }
  },
  alphadropout: {
    label: 'Alpha Dropout',
    icon: '🅰️',
    color: familyColor('alphadropout'),
    desc: 'Dropout that keeps its average and spread — the pair for a SELU gate',
    defaults: { rate: 0.2 }
  },
  gaussnoise: {
    label: 'Noise',
    icon: '🌫️',
    color: familyColor('gaussnoise'),
    desc: 'Adds a little random fuzz while training only, so the model stops relying on exact pixels',
    defaults: { std: 0.05 }
  },
  start: {
    label: 'Start',
    icon: '🟢',
    color: familyColor('start'),
    desc: 'Entry point of the network',
    defaults: {}
  },
  end: {
    label: 'End',
    icon: '🏁',
    color: familyColor('end'),
    desc: 'Exit point of the network',
    defaults: {}
  },
  note: {
    label: 'Note',
    icon: '📝',
    color: familyColor('note'),
    desc: 'Canvas annotation — ignored by training',
    defaults: { text: 'Note' }
  }
}

export function uid() {
  return Math.random().toString(36).slice(2, 9)
}

// New projects deliberately start with no prebuilt network. Users choose each block.
export function defaultModel(): LayerNode[] {
  return []
}

/* Offline quick-export support. The backend exporters are the authority; these
   are for the plain subset, and they REFUSE loudly instead of emitting wrong code. */
const TORCH_ACT: Record<string, string> = {
  relu: 'ReLU', leaky_relu: 'LeakyReLU', elu: 'ELU', selu: 'SELU', gelu: 'GELU',
  silu: 'SiLU', mish: 'Mish', sigmoid: 'Sigmoid', tanh: 'Tanh', softmax: 'Softmax',
  hardtanh: 'Hardtanh', prelu: 'PReLU',
}
const KERAS_ACT: Record<string, string> = {
  relu: 'relu', leaky_relu: 'leaky_relu', elu: 'elu', selu: 'selu', gelu: 'gelu',
  silu: 'silu', mish: 'mish', sigmoid: 'sigmoid', tanh: 'tanh', softmax: 'softmax',
  hardtanh: 'hard_tanh',
}
const flatDim = (sh: string) => sh.split('×').reduce((acc, t) => acc * (Number(t) || 0), 1)
// Blocks that turn a picture into one long list, so no extra Flatten is needed.
const ALREADY_FLAT: LayerType[] = ['flatten', 'gap', 'globalmaxpool']
// Blocks that work on a grid of pixels and leave it as a grid.
const KEEPS_A_GRID: LayerType[] = [
  'conv2d', 'maxpool', 'avgpool', 'resblock', 'dropout2d', 'pad', 'upsample', 'convtranspose',
  'pixelshuffle', 'adaptivepool', 'bottleneck', 'invertedresidual', 'spatialattention', 'seblock',
]
const needsFlatten = (ls: LayerNode[], idx: number) => {
  const before = ls.slice(0, idx)
  if (before.some((x) => ALREADY_FLAT.includes(x.type))) return false
  return idx === 0 || before.some((x) => KEEPS_A_GRID.includes(x.type))
}
const dimOf = (sh: string) => (sh.includes('×') ? flatDim(sh) : Number(sh))
const isCsv = (ds: string) => String(ds).toLowerCase().startsWith('csv:')
/* Refusals that apply to BOTH offline generators. */
const QUICK_EXPORT_SHARED = (ls: LayerNode[], dataset = 'mnist') => {
  if (isCsv(dataset)) return "Code export covers picture models only so far — a spreadsheet model does train from your canvas blocks, but there is no export for it yet. Use an image dataset (mnist / fashion / cifar10 / your own image folder)."
  if (ls.some((l) => l.type === 'resblock')) return "🧬 Residual Blocks need the skip-connection graph — quick export cannot emit them. Start the backend (cd backend && python main.py) and press Export again; it will emit the PyTorch twin with the skip connections intact."
  if (ls.some((l) => l.type === 'seblock')) return "🎚️ The SE Block branches (average the maps, score them, multiply), which quick export cannot emit. Start the backend (cd backend && python main.py) and press Export again; the PyTorch export includes the SEBlock class."
  // Blocks that need a small class of their own, or that Keras Sequential cannot
  // express at all. The full backend export handles the PyTorch ones properly.
  const needsAClass: Array<[LayerType, string, string]> = [
    ['bottleneck', '🏛️', 'the Bottleneck block'],
    ['invertedresidual', '🔁', 'the Inverted Residual block'],
    ['spatialattention', '🎯', 'the Spatial Attention block'],
    ['gaussnoise', '🌫️', 'the Noise block'],
  ]
  for (const [type, icon, name] of needsAClass) {
    if (ls.some((l) => l.type === type))
      return `${icon} Quick export cannot emit ${name} — it needs a small class of its own. Start the backend (cd backend && python main.py) and press Export again; the PyTorch export includes it.`
  }
  const flat = ls.findIndex((l) => l.type === 'flatten')
  if (flat !== -1 && ls.slice(flat + 1).some((l) => KEEPS_A_GRID.includes(l.type) || l.type === 'gap' || l.type === 'globalmaxpool'))
    return "That stack has a picture block after a Flatten — it can't run (the tensor is already 1-D). Move it above the Flatten, then export."
  return null
}

/* PyTorch: everything that does not need a class of its own can be emitted. */
const QUICK_EXPORT_UNSUPPORTED = (ls: LayerNode[], dataset = 'mnist') => QUICK_EXPORT_SHARED(ls, dataset)

/* Keras Sequential has no way to express four more of them — refuse and say which. */
const QUICK_EXPORT_UNSUPPORTED_KERAS = (ls: LayerNode[], dataset = 'mnist') => {
  const shared = QUICK_EXPORT_SHARED(ls, dataset)
  if (shared) return shared
  if (ls.some((l) => l.type === 'pad' && String(l.params.kind ?? 'zero').toLowerCase() === 'reflect'))
    return "🖼️ Reflect padding has no Keras Sequential equivalent, so quick export refuses it. Start the backend and export PyTorch, or switch that Pad block to 'zero'."
  if (ls.some((l) => l.type === 'pixelshuffle'))
    return "🧩 Quick export cannot emit Pixel Shuffle for Keras — it rearranges channels into pixels, which a Keras Sequential cannot do. Start the backend and export PyTorch, or use a Resize block instead."
  if (ls.some((l) => l.type === 'adaptivepool'))
    return "📐 Quick export cannot emit Pool-to-size for Keras — its window is worked out from the input size. Start the backend and export PyTorch, or use AvgPool/MaxPool with a fixed window."
  const bad = ls.find((l) => l.type === 'convtranspose' &&
    Number(l.params.padding ?? 1) !== 0 &&
    Number(l.params.kernel ?? 3) - 2 * Number(l.params.padding ?? 1) !== Number(l.params.stride ?? 2))
  if (bad) return `🖨️ That Upsample Conv (kernel ${bad.params.kernel}, stride ${bad.params.stride}, padding ${bad.params.padding}) lands between Keras' 'valid' and 'same' padding, so the Keras file would be a different size from your canvas. Set padding to 0 (or kernel = stride + 2 × padding), or export PyTorch through the backend.`
  return null
}

export function generatePythonCode(layers: LayerNode[], dataset: string = 'mnist'): string {
  const meta = datasetMeta(dataset)
  const steps = simulateShapes(layers, meta)
  const lines: string[] = []
  lines.push('# Generated by CNNbuddy — PyTorch version (run with: python model_pytorch.py)')
  lines.push('import torch')
  lines.push('import torch.nn as nn')
  lines.push('')
  lines.push(`in_channels = ${meta.inChannels}`)
  lines.push(`input_size = ${meta.inputSize}`)
  lines.push(`num_classes = ${meta.numClasses}`)
  lines.push('')
  const unsupported = QUICK_EXPORT_UNSUPPORTED(layers, dataset)
  if (unsupported) throw new Error(unsupported)
  lines.push('model = nn.Sequential(')
  for (const [i, l] of layers.entries()) {
    if (l.type === 'conv2d') {
      const cin = i === 0 || layers.slice(0, i).every(x => x.type !== 'conv2d') ? meta.inChannels : Number(layers.slice(0, i).reverse().find(x => x.type === 'conv2d')!.params.filters)
      const groups = Number(l.params.groups ?? 1)
      lines.push(`    nn.Conv2d(${cin}, ${l.params.filters}, ${l.params.kernel}, stride=${l.params.stride}, padding=${l.params.padding}${groups > 1 ? `, groups=${groups}` : ''}),`)
    } else if (l.type === 'activation') {
      const kind = String(l.params.kind).toLowerCase()
      const nn = TORCH_ACT[kind]
      if (!nn) throw new Error(`Quick export doesn't know the "${kind}" gate — use relu/tanh/sigmoid/gelu/silu or export through the backend.`)
      lines.push(kind === 'softmax' ? '    nn.Softmax(dim=1),' : `    nn.${nn}(),`)
    } else if (l.type === 'maxpool') lines.push(`    nn.MaxPool2d(${l.params.size}, stride=${l.params.stride}),`)
    else if (l.type === 'avgpool') lines.push(`    nn.AvgPool2d(${l.params.size}, stride=${l.params.stride}),`)
    else if (l.type === 'gap') {
      lines.push('    nn.AdaptiveAvgPool2d(1),  # global average pooling: each feature map becomes one number')
      lines.push('    nn.Flatten(),')
    }
    else if (l.type === 'batchnorm') {
      const sh = String(steps[i]?.inShape ?? '')
      lines.push(sh.includes('×') ? `    nn.BatchNorm2d(${Number(sh.split('×').pop()) || 32}),` : `    nn.BatchNorm1d(${dimOf(sh)}),`)
    }
    else if (l.type === 'dropout') lines.push(`    nn.Dropout(${l.params.rate}),`)
    else if (l.type === 'dropout2d') lines.push(`    nn.Dropout2d(${l.params.rate}),`)
    else if (l.type === 'alphadropout') lines.push(`    nn.AlphaDropout(${l.params.rate}),`)
    else if (l.type === 'flatten') lines.push('    nn.Flatten(),')
    else if (l.type === 'globalmaxpool') {
      lines.push('    nn.AdaptiveMaxPool2d(1),')
      lines.push('    nn.Flatten(),')
    }
    else if (l.type === 'pad') {
      const n = Number(l.params.size ?? 1)
      lines.push(String(l.params.kind ?? 'zero').toLowerCase() === 'reflect' ? `    nn.ReflectionPad2d(${n}),` : `    nn.ZeroPad2d(${n}),`)
    }
    else if (l.type === 'upsample') {
      const scale = Number(l.params.scale ?? 2)
      lines.push(String(l.params.mode ?? 'nearest').toLowerCase() === 'bilinear'
        ? `    nn.Upsample(scale_factor=${scale}, mode='bilinear', align_corners=False),`
        : `    nn.Upsample(scale_factor=${scale}, mode='nearest'),`)
    }
    else if (l.type === 'convtranspose') {
      const sh = String(steps[i]?.inShape ?? '')
      const cin = Number(sh.split('×').pop()) || meta.inChannels
      lines.push(`    nn.ConvTranspose2d(${cin}, ${l.params.filters}, ${l.params.kernel}, stride=${l.params.stride}, padding=${l.params.padding}),`)
    }
    else if (l.type === 'groupnorm') {
      const sh = String(steps[i]?.inShape ?? '')
      lines.push(sh.includes('×')
        ? `    nn.GroupNorm(${Number(l.params.groups ?? 4)}, ${Number(sh.split('×').pop()) || 32}),`
        : `    nn.LayerNorm(${dimOf(sh)}),  # after a Flatten, GroupNorm is LayerNorm over the list`)
    }
    else if (l.type === 'adaptivepool') {
      const size = Number(l.params.size ?? 4)
      const cls = String(l.params.kind ?? 'avg').toLowerCase() === 'max' ? 'AdaptiveMaxPool2d' : 'AdaptiveAvgPool2d'
      lines.push(`    nn.${cls}(${size}),  # pool down to exactly ${size}×${size}`)
    }
    else if (l.type === 'pixelshuffle') {
      lines.push(`    nn.PixelShuffle(${Number(l.params.scale ?? 2)}),  # channels become pixels`)
    }
    else if (l.type === 'dense') {
      const sh = String(steps[i]?.inShape ?? '')
      if (needsFlatten(layers, i)) lines.push('    nn.Flatten(),')
      lines.push(`    nn.Linear(${dimOf(sh)}, ${l.params.units}),`)
    }
    // start / end / note: canvas markers — no code emitted
  }
  const lastDense = [...layers].reverse().find(l => l.type === 'dense')
  const tail = lastDense ? Number(lastDense.params.units) : meta.numClasses
  if (tail !== meta.numClasses) lines.push(`    nn.Linear(${tail}, ${meta.numClasses}),`)
  lines.push(')')
  lines.push('')
  lines.push('if __name__ == "__main__":')
  lines.push('    x = torch.randn(1, in_channels, input_size, input_size)')
  lines.push('    print(model(x).shape)')
  return lines.join('\n')
}

export function generateKerasCode(layers: LayerNode[], dataset: string = 'mnist'): string {
  const meta = datasetMeta(dataset)
  const steps = simulateShapes(layers, meta)
  const lines: string[] = []
  lines.push('# Generated by CNNbuddy — Keras / TensorFlow version (run with: python model_keras.py)')
  lines.push('import tensorflow as tf')
  lines.push('from tensorflow import keras')
  lines.push('from tensorflow.keras import layers')
  lines.push('')
  const unsupported = QUICK_EXPORT_UNSUPPORTED_KERAS(layers, dataset)
  if (unsupported) throw new Error(unsupported)
  lines.push('model = keras.Sequential([')
  lines.push(`    layers.Input(shape=${JSON.stringify(meta.shape)}),`)
  for (const [i, l] of layers.entries()) {
    if (l.type === 'conv2d') {
      const pad = Number(l.params.padding) >= 1 ? 'same' : 'valid'
      const groups = Number(l.params.groups ?? 1)
      // no hardcoded activation — the canvas speaks for itself
      lines.push(`    layers.Conv2D(${l.params.filters}, ${l.params.kernel}, strides=${l.params.stride}, padding="${pad}"${groups > 1 ? `, groups=${groups}` : ''}),`)
    } else if (l.type === 'activation') {
      const act = String(l.params.kind).toLowerCase()
      if (act === 'prelu') {
        lines.push('    layers.PReLU(),')
      } else {
        const k = KERAS_ACT[act]
        if (!k) throw new Error(`Quick export doesn't know the "${act}" gate — use relu/tanh/sigmoid/gelu/silu or export through the backend.`)
        lines.push(`    layers.Activation("${k}"),`)
      }
    } else if (l.type === 'maxpool') lines.push(`    layers.MaxPooling2D(pool_size=${l.params.size}, strides=${l.params.stride}),`)
    else if (l.type === 'avgpool') lines.push(`    layers.AveragePooling2D(pool_size=${l.params.size}, strides=${l.params.stride}),`)
    else if (l.type === 'gap') lines.push('    layers.GlobalAveragePooling2D(),  # the result is already flat')
    else if (l.type === 'batchnorm') lines.push('    layers.BatchNormalization(),')
    else if (l.type === 'dropout') lines.push(`    layers.Dropout(${l.params.rate}),`)
    else if (l.type === 'dropout2d') lines.push(`    layers.SpatialDropout2D(${l.params.rate}),`)
    else if (l.type === 'alphadropout') lines.push(`    layers.AlphaDropout(${l.params.rate}),`)
    else if (l.type === 'flatten') lines.push('    layers.Flatten(),')
    else if (l.type === 'globalmaxpool') lines.push('    layers.GlobalMaxPooling2D(),  # already flat')
    else if (l.type === 'pad') lines.push(`    layers.ZeroPadding2D(${Number(l.params.size ?? 1)}),`)
    else if (l.type === 'upsample') {
      const size = Number(String(steps[i]?.outShape ?? '8×8×1').split('×')[0]) || 1
      const mode = String(l.params.mode ?? 'nearest').toLowerCase() === 'bilinear' ? 'bilinear' : 'nearest'
      lines.push(`    layers.Resizing(${size}, ${size}, interpolation="${mode}"),  # resized to the canvas size`)
    }
    else if (l.type === 'convtranspose') {
      const pad = Number(l.params.padding ?? 0) ? 'same' : 'valid'
      lines.push(`    layers.Conv2DTranspose(${l.params.filters}, ${l.params.kernel}, strides=${l.params.stride}, padding="${pad}"),`)
    }
    else if (l.type === 'groupnorm') {
      const sh = String(steps[i]?.inShape ?? '')
      lines.push(sh.includes('×')
        ? `    layers.GroupNormalization(groups=${Number(l.params.groups ?? 4)}),  # needs Keras 3 / TF 2.16+`
        : '    layers.LayerNormalization(),')
    }
    else if (l.type === 'dense') {
      const sh = String(steps[i]?.inShape ?? '')
      if (needsFlatten(layers, i)) lines.push('    layers.Flatten(),')
      lines.push(`    layers.Dense(${l.params.units}),`)
    }
    // start / end / note: canvas markers — no code emitted
  }
  const lastDense = [...layers].reverse().find(l => l.type === 'dense')
  if (!lastDense || Number(lastDense.params.units) !== meta.numClasses) lines.push(`    layers.Dense(${meta.numClasses}),`)
  lines.push('])')
  lines.push('model.compile(optimizer="adam", loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])')
  lines.push('model.summary()')
  return lines.join('\n')
}

/* Shared: model definition lines from quick export (refuses ResBlocks / bad order). */
const torchModelPart = (layers: LayerNode[], ds: string, header: string): string => {
  const base = generatePythonCode(layers, ds)
  const cut = base.lastIndexOf('\nif __name__ == "__main__":')
  const raw = cut === -1 ? base : base.slice(0, cut)
  return raw.replace('# Generated by CNNbuddy — PyTorch version (run with: python model_pytorch.py)', header)
}

/* Runnable training script export — the model from your canvas plus the exact
   hyperparameters from the Train panel, as one self-contained .py file.
   Same subset as quick export: plain Sequential CNNs only (no ResBlocks/CSV).
   PyTorch required (torch + torchvision), like any other training run. */
export function generateTrainingScript(layers: LayerNode[], settings: TrainSettings): string {
  const ds = String(settings.dataset ?? 'mnist').toLowerCase()
  if (ds.startsWith('csv:')) {
    throw new Error('A spreadsheet model does train from your canvas blocks, but the training-script export only covers the built-in picture datasets (mnist / fashion / cifar10) so far.')
  }
  if (ds.startsWith('custom:')) {
    throw new Error('Training-script export covers the built-in datasets (mnist / fashion / cifar10). For your own images, use Export PyTorch and point its ImageFolder at your folder.')
  }
  const modelPart = torchModelPart(layers, ds, '# Generated by CNNbuddy — runnable training script (run with: python train_model.py)')

  const epochs = Number(settings.epochs) || 5
  const batch = Number(settings.batchSize) || 32
  const lr = Number(settings.learningRate) || 0.001
  const opt = String(settings.optimizer ?? 'adam').toLowerCase()
  const schedule = settings.lrSchedule === 'cosine' || settings.lrSchedule === 'step' ? settings.lrSchedule : 'none'
  const isCifar = ds.startsWith('cifar')
  const isFashion = ds.startsWith('fashion')
  const dsClass = isCifar ? 'datasets.CIFAR10' : isFashion ? 'datasets.FashionMNIST' : 'datasets.MNIST'
  const norm = isCifar
    ? 'transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))'
    : isFashion
      ? 'transforms.Normalize((0.2860,), (0.3530,))'
      : 'transforms.Normalize((0.1307,), (0.3081,))'

  return [
    modelPart,
    '',
    '# ── training (hyperparameters baked in from your CNNbuddy Train panel)',
    `EPOCHS = ${epochs}`,
    `BATCH_SIZE = ${batch}`,
    `LR = ${lr}`,
    `OPTIMIZER = "${opt}"  # adam | sgd`,
    `LR_SCHEDULE = "${schedule}"  # none | cosine | step`,
    '',
    'from torchvision import datasets, transforms',
    'from torch.utils.data import DataLoader',
    '',
    `tf_ = transforms.Compose([transforms.ToTensor(), ${norm}])`,
    `train_ds = ${dsClass}(root="./data", train=True, download=True, transform=tf_)`,
    `test_ds = ${dsClass}(root="./data", train=False, download=True, transform=tf_)`,
    'train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)',
    'test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)',
    '',
    'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")',
    'model = model.to(device)',
    'criterion = torch.nn.CrossEntropyLoss()',
    'optimizer = torch.optim.Adam(model.parameters(), lr=LR) if OPTIMIZER == "adam" else torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)',
    'scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS) if LR_SCHEDULE == "cosine" else torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, EPOCHS // 3), gamma=0.1) if LR_SCHEDULE == "step" else None',
    '',
    'for epoch in range(1, EPOCHS + 1):',
    '    model.train()',
    '    running_loss, correct, total = 0.0, 0, 0',
    '    for x, y in train_loader:',
    '        x, y = x.to(device), y.to(device)',
    '        optimizer.zero_grad()',
    '        out = model(x)',
    '        loss = criterion(out, y)',
    '        loss.backward()',
    '        optimizer.step()',
    '        running_loss += loss.item() * x.size(0)',
    '        correct += (out.argmax(1) == y).sum().item()',
    '        total += y.size(0)',
    '    model.eval()',
    '    val_correct, val_total = 0, 0',
    '    with torch.no_grad():',
    '        for x, y in test_loader:',
    '            x, y = x.to(device), y.to(device)',
    '            val_correct += (model(x).argmax(1) == y).sum().item()',
    '            val_total += y.size(0)',
    '    print(f"epoch {epoch}/{EPOCHS}  loss={running_loss/total:.4f}  train_acc={correct/total:.4f}  val_acc={val_correct/val_total:.4f}")',
    '    if scheduler is not None: scheduler.step()',
    '',
    'torch.save(model.state_dict(), "cnnbuddy_model.pt")',
    'print("Saved cnnbuddy_model.pt")',
    '',
  ].join('\n')
}

/* Multi-PC training export — DistributedDataParallel. Your canvas architecture +
   Train-panel settings, wrapped in torchrun-ready code. Same honesty rules as the
   single-PC script: built-in datasets or your own local image folder; ResBlocks refused.
   NOTE ON HARDWARE: DDP replicates the FULL model on every node (RAM is not pooled —
   real sharding across machines is FSDP/pipeline parallelism, a much bigger lift),
   gradients sync over LAN. Expect a healthy speedup for CNNs, not x5 on CPUs. */
export function generateDdpTrainingScript(layers: LayerNode[], settings: TrainSettings): string {
  const ds = String(settings.dataset ?? 'mnist').toLowerCase()
  if (ds.startsWith('csv:')) {
    throw new Error('DDP export trains picture datasets (mnist / fashion / cifar10 / your local image folder) — spreadsheet models are not exported yet.')
  }
  const isCustom = ds.startsWith('custom:')
  const customName = isCustom ? ds.split(':')[1] : null
  const isCifar = ds.startsWith('cifar')
  const isFashion = ds.startsWith('fashion')
  const dsClass = isCifar ? 'datasets.CIFAR10' : isFashion ? 'datasets.FashionMNIST' : 'datasets.MNIST'
  const norm = isCifar
    ? 'transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))'
    : isFashion
      ? 'transforms.Normalize((0.2860,), (0.3530,))'
      : 'transforms.Normalize((0.1307,), (0.3081,))'
  const epochs = Number(settings.epochs) || 5
  const batch = Number(settings.batchSize) || 32
  const lr = Number(settings.learningRate) || 0.001
  const opt = String(settings.optimizer ?? 'adam').toLowerCase()
  const schedule = settings.lrSchedule === 'cosine' || settings.lrSchedule === 'step' ? settings.lrSchedule : 'none'

  let modelPart = torchModelPart(layers, ds, '# Generated by CNNbuddy — multi-PC training · DistributedDataParallel (torchrun)')
  const prefix = isCustom
    ? 'import os\nNUM_CLASSES = int(os.environ.get("CNNbuddy_NUM_CLASSES", "10"))  # REQUIRED for custom folders — set to YOUR class count\n'
    : ''
  if (isCustom) modelPart = modelPart.replace('num_classes = 10', 'num_classes = NUM_CLASSES')

  const dataLines = isCustom
    ? [
        'tf_ = transforms.Compose([',
        '    transforms.Resize((64, 64)),',
        '    transforms.ToTensor(),',
        '    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),',
        '])',
        '# Each PC reads ITS OWN local shard of the same dataset (classes must match,',
        '# folder layout: one subfolder per class). Data never leaves each PC.',
        'DATA_DIR = os.environ.get("CNNbuddy_DATA_DIR", os.path.join(".", "data", "custom", "' + customName + '"))',
        'full = datasets.ImageFolder(DATA_DIR, transform=tf_)',
        'n_test = max(1, int(0.2 * len(full)))',
        'gen = torch.Generator().manual_seed(42)',
        'perm = torch.randperm(len(full), generator=gen).tolist()',
        'test_ds = torch.utils.data.Subset(full, perm[:n_test])',
        'train_ds = torch.utils.data.Subset(full, perm[n_test:])',
        'train_sampler = None  # every node trains on ALL of its local data; gradients are averaged',
      ]
    : [
        `tf_ = transforms.Compose([transforms.ToTensor(), ${norm}])`,
        `# Builtin datasets — point ./data at a copy if you don't want re-downloads on every node`,
        `train_ds = ${dsClass}(root="./data", train=True, download=True, transform=tf_)`,
        `test_ds = ${dsClass}(root="./data", train=False, download=True, transform=tf_)`,
        'from torch.utils.data.distributed import DistributedSampler',
        'train_sampler = DistributedSampler(train_ds, num_replicas=WORLD_SIZE, rank=RANK, shuffle=True) if WORLD_SIZE > 1 else None',
      ]

  return [
    prefix + modelPart,
    '',
    '# ── Multi-PC training on ONE LAN — 2 to ~5 nodes, no cloud ─────────────',
    '# 1) Every PC installs:  pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.1" "torchvision>=0.19.1"',
    '#    (drop --index-url … to get CUDA wheels on NVIDIA machines)',
    '# 2) Put the dataset on each PC in ./data (copy your CNNbuddy backend/data folder).',
    '#    Custom folders: one subfolder per class, classes identical everywhere, shards roughly equal in size.',
    '# 3) Pick a coordinator PC; find its IP with  ipconfig  (Windows) /  ip a  (Linux/macOS)',
    '# 4) On EVERY PC, from this folder (coordinator = node_rank 0):',
    '#      torchrun --nnodes=<N> --node_rank=<0..N-1> --nproc_per_node=1 \\',
    '#               --master_addr=<coordinator-IP> --master_port=29500 train_ddp.py',
    '#    Same file, different node_rank. Windows PowerShell: same command works as-is.',
    '#',
    '# Honest expectations: each node holds a FULL model copy (DDP replicates — RAM is',
    '# NOT pooled) and gradients are averaged each step over your LAN. With 5 CPUs expect',
    '# roughly a 1.3×–1.8× speedup for small CNNs, not 5× — sync overhead dominates.',
    '# Global batch = BATCH_SIZE × nodes. CPU nodes → gloo backend; NVIDIA nodes → nccl automatically.',
    'import os',
    'import torch',
    'import torch.distributed as dist',
    'from torch.utils.data import DataLoader',
    'from torchvision import datasets, transforms',
    '',
    'RANK = int(os.environ.get("RANK", "0"))',
    'WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))',
    'LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))',
    'if torch.cuda.is_available():',
    '    backend, device = "nccl", torch.device("cuda", LOCAL_RANK)',
    '    torch.cuda.set_device(device)',
    'else:',
    '    backend, device = "gloo", torch.device("cpu")',
    'if WORLD_SIZE > 1:',
    '    dist.init_process_group(backend)',
    '    if RANK == 0:',
    '        print(f"Distributed run: WORLD_SIZE={WORLD_SIZE}, backend={backend}")',
    '',
    `EPOCHS = ${epochs}`,
    `BATCH_SIZE = ${batch}  # per node — global batch = × WORLD_SIZE`,
    `LR = ${lr}`,
    `OPTIMIZER = "${opt}"  # adam | sgd`,
    `LR_SCHEDULE = "${schedule}"  # none | cosine | step`,
    '',
    ...dataLines,
    'train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=train_sampler, shuffle=(train_sampler is None))',
    'test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)',
    '',
    'model = model.to(device)',
    'if WORLD_SIZE > 1:',
    '    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[LOCAL_RANK] if device.type == "cuda" else None)',
    'criterion = torch.nn.CrossEntropyLoss()',
    'optimizer = torch.optim.Adam(model.parameters(), lr=LR) if OPTIMIZER == "adam" else torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)',
    'scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS) if LR_SCHEDULE == "cosine" else torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, EPOCHS // 3), gamma=0.1) if LR_SCHEDULE == "step" else None',
    '',
    'for epoch in range(1, EPOCHS + 1):',
    '    if train_sampler is not None:',
    '        train_sampler.set_epoch(epoch)',
    '    model.train()',
    '    running_loss, correct, total = 0.0, 0, 0',
    '    for x, y in train_loader:',
    '        x, y = x.to(device), y.to(device)',
    '        optimizer.zero_grad()',
    '        out = model(x)',
    '        loss = criterion(out, y)',
    '        loss.backward()',
    '        optimizer.step()',
    '        running_loss += loss.item() * x.size(0)',
    '        correct += (out.argmax(1) == y).sum().item()',
    '        total += y.size(0)',
    '    if RANK == 0:',
    '        model.eval()',
    '        val_correct, val_total = 0, 0',
    '        with torch.no_grad():',
    '            for x, y in test_loader:',
    '                x, y = x.to(device), y.to(device)',
    '                val_correct += (model(x).argmax(1) == y).sum().item()',
    '                val_total += y.size(0)',
    '        print(f"epoch {epoch}/{EPOCHS}  loss={running_loss/total:.4f}  train_acc={correct/total:.4f}  val_acc={val_correct/val_total:.4f}")',
    '    if scheduler is not None: scheduler.step()',
    '    if WORLD_SIZE > 1:',
    '        dist.barrier()',
    '',
    'if RANK == 0:',
    '    raw = model.module if hasattr(model, "module") else model',
    '    torch.save(raw.state_dict(), "cnnbuddy_model.pt")',
    '    print("Saved cnnbuddy_model.pt (node 0)")',
    'if WORLD_SIZE > 1:',
    '    dist.destroy_process_group()',
    '',
  ].join('\n')
}


/* Pipeline-parallel multi-PC export — THE answer to "model parts (small or big) go to each PC".
   Unlike DDP, the canvas architecture is physically SPLIT across nodes: each PC constructs and
   owns only its slice. Weak PCs get fewer layers via CNNbuddy_STAGE_LAYERS="2,1,3" (same value
   on every node; sum must equal the layer count; default = even split). Local data on every
   node, activations flow forward, gradients flow backward hop-by-hop. The model's WEIGHTS,
   gradients and optimizer state genuinely are split (that is the honest "combined RAM" for one
   model), but RAM is NOT pooled for arbitrary use, and one-batch-at-a-time means throughput is
   NOT DDP. ResBlocks refused (sequential slices only). CSV refused (spreadsheet models are not exported yet).
   NOTE: every node iterates the SAME dataset in the SAME seeded order — pipeline parallelism
   shows every node every sample; data is not sharded (that part belongs to DDP). */
export function generatePipelineTrainingScript(layers: LayerNode[], settings: TrainSettings): string {
  const ds = String(settings.dataset ?? 'mnist').toLowerCase()
  if (ds.startsWith('csv:')) {
    throw new Error('Pipeline export trains picture datasets (mnist / fashion / cifar10 / your local image folder) — spreadsheet models are not exported yet.')
  }
  const isCustom = ds.startsWith('custom:')
  const customName = isCustom ? ds.split(':')[1] : null
  const isCifar = ds.startsWith('cifar')
  const isFashion = ds.startsWith('fashion')
  const dsClass = isCifar ? 'datasets.CIFAR10' : isFashion ? 'datasets.FashionMNIST' : 'datasets.MNIST'
  const norm = isCifar
    ? 'transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))'
    : isFashion
      ? 'transforms.Normalize((0.2860,), (0.3530,))'
      : 'transforms.Normalize((0.1307,), (0.3081,))'
  const epochs = Number(settings.epochs) || 5
  const batch = Number(settings.batchSize) || 32
  const lr = Number(settings.learningRate) || 0.001
  const opt = String(settings.optimizer ?? 'adam').toLowerCase()
  const schedule = settings.lrSchedule === 'cosine' || settings.lrSchedule === 'step' ? settings.lrSchedule : 'none'

  let modelPart = torchModelPart(layers, ds, '# Generated by CNNbuddy — multi-PC PIPELINE training (torchrun, one file per node)')
  if (isCustom) {
    modelPart = modelPart.replace('import torch.nn as nn\n',
      'import os\nimport torch.nn as nn\nNUM_CLASSES = int(os.environ.get("CNNbuddy_NUM_CLASSES", "10"))  # REQUIRED — set to YOUR class count\n')
    modelPart = modelPart.replace('num_classes = 10', 'num_classes = NUM_CLASSES')
  }

  const dataLines = isCustom
    ? [
        'tf_ = transforms.Compose([',
        '    transforms.Resize((64, 64)),',
        '    transforms.ToTensor(),',
        '    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),',
        '])',
        '# EVERY node needs the SAME dataset, downloaded locally — pipeline parallelism shows',
        '# every node every sample; only activations / gradients cross the LAN.',
        'DATA_DIR = os.environ.get("CNNbuddy_DATA_DIR", os.path.join(".", "data", "custom", "' + customName + '"))',
        'full = datasets.ImageFolder(DATA_DIR, transform=tf_)',
        'n_test = max(1, int(0.2 * len(full)))',
        'gen = torch.Generator().manual_seed(42)',
        'perm = torch.randperm(len(full), generator=gen).tolist()',
        'test_ds = torch.utils.data.Subset(full, perm[:n_test])',
        'train_ds = torch.utils.data.Subset(full, perm[n_test:])',
      ]
    : [
        `tf_ = transforms.Compose([transforms.ToTensor(), ${norm}])`,
        `train_ds = ${dsClass}(root="./data", train=True, download=True, transform=tf_)`,
        `test_ds = ${dsClass}(root="./data", train=False, download=True, transform=tf_)`,
      ]

  return [
    modelPart,
    '',
    '# === CNNbuddy PIPELINE EXPORT START ===',
    '# Multi-PC training where the MODEL ITSELF IS SPLIT across nodes.',
    '# 1) Same Python + torch on every PC (CPU wheels fine; gloo over LAN, no cloud):',
    '#      pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.1" "torchvision>=0.19.1"',
    '# 2) Put the SAME dataset on every PC in ./data (copy your backend/data folder).',
    '# 3) Find the coordinator IP (node_rank 0):  ipconfig  /  ip a',
    '# 4) On EVERY PC:',
    '#      torchrun --nnodes=<N> --node_rank=<0..N-1> --nproc_per_node=1 \\',
    '#               --master_addr=<coordinator-IP> --master_port=29500 train_pipe.py',
    '#',
    '# ── "Small parts on weak PCs, big parts on strong PCs" — AUTOMATIC ───────',
    '# Leave CNNbuddy_STAGE_LAYERS unset: every node runs a 2-second matmul benchmark,',
    '# scores are all-gathered over the LAN, and layers are allocated proportionally',
    '# (largest-remainder; a node with a GPU gets a much bigger slice). To override:',
    '#      Windows PowerShell:  $env:CNNbuddy_STAGE_LAYERS="2,2,4"',
    '#      Linux/macOS:         export CNNbuddy_STAGE_LAYERS="2,2,4"',
    '# ── Honest expectations ───────────────────────────────────────────────────',
    '# • One batch at a time — every node works, then activations flow forward and',
    '#   gradients flow backward, hop by hop. Latency per batch = SUM of all nodes.',
    '# • Throughput is NOT higher than one good PC. Use DDP for speed on models that',
    '#   fit; use this when the model does NOT fit on one machine.',
    '# • Model weights + gradients + optimizer state ARE divided across nodes.',
    '# • Every node saves its shard as cnnbuddy_model_stage<RANK>.pt — see reassembly below.',
    '# ── Reassembly (on any one PC, after training) ────────────────────────────',
    '# Stage modules are named by their ORIGINAL layer indices ("0", "3", …), so all',
    '# shards merge into a full model state dict:',
    '#      import torch',
    '#      sd = {}',
    '#      for r in range(WORLD_SIZE):',
    '#          sd.update(torch.load(f"cnnbuddy_model_stage{r}.pt", map_location="cpu"))',
    '#      model = nn.Sequential(...)   # rebuild with the same canvas, WORLD_SIZE=1',
    '#      model.load_state_dict(sd)',
    '# === CNNbuddy PIPELINE EXPORT END ===',
    'import os',
    'import torch.distributed as dist',
    'from torch.utils.data import DataLoader',
    'from torchvision import datasets, transforms',
    '',
    'RANK = int(os.environ.get("RANK", "0"))',
    'WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))',
    'LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))',
    'if torch.cuda.is_available():',
    '    device = torch.device("cuda", LOCAL_RANK)',
    '    torch.cuda.set_device(device)',
    '    dist_backend = "nccl"',
    'else:',
    '    device = torch.device("cpu")',
    '    dist_backend = "gloo"',
    'if WORLD_SIZE > 1:',
    '    dist.init_process_group(dist_backend)',
    '    if RANK == 0:',
    '        print(f"Pipeline run: WORLD_SIZE={WORLD_SIZE}, backend={dist_backend}")',
    '',
    `EPOCHS = ${epochs}`,
    `BATCH_SIZE = ${batch}`,
    `LR = ${lr}`,
    `OPTIMIZER = "${opt}"  # adam | sgd`,
    `LR_SCHEDULE = "${schedule}"  # none | cosine | step`,
    '',
    '# === CNNbuddy DATA START ===',
    ...dataLines,
    '# every node iterates the SAME order — no distributed sampler (pipeline requirement)',
    'loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(1234))',
    '# === CNNbuddy DATA END ===',
    '',
    '# ── Stage slicing — named by ORIGINAL global layer index so shards reassemble',
    'ALL = list(model)  # the nn.Sequential built above',
    'N_LAYERS = len(ALL)',
    'def _benchmark_score():',
    '    """2-second float32 matmul benchmark. Higher score = stronger node = more layers."""',
    '    import time',
    '    a = torch.rand(256, 256, device=device)',
    '    b = torch.rand(256, 256, device=device)',
    '    if device.type == "cuda":',
    '        torch.cuda.synchronize()',
    '    start = time.time()',
    '    iters = 0',
    '    while time.time() - start < 2.0:',
    '        c = a.matmul(b)',
    '        iters += 1',
    '    if device.type == "cuda":',
    '        torch.cuda.synchronize()',
    '    return float(iters)',
    '',
    'def _allocate_layers(n_layers, weights):',
    '    """Largest-remainder allocation of n_layers across nodes, proportional to weights; min 1 each."""',
    '    total_w = sum(weights)',
    '    if total_w <= 0:',
    '        base_n, rem = divmod(n_layers, len(weights))',
    '        return [base_n + (1 if i < rem else 0) for i in range(len(weights))]',
    '    raw = [n_layers * w / total_w for w in weights]',
    '    base = [max(1, int(r)) for r in raw]',
    '    while sum(base) > n_layers:',
    '        i = max((j for j in range(len(base)) if base[j] > 1), key=lambda j: base[j] - raw[j])',
    '        base[i] -= 1',
    '    rem = n_layers - sum(base)',
    '    order = sorted(range(len(base)), key=lambda j: raw[j] - int(raw[j]), reverse=True)',
    '    for i in range(rem):',
    '        base[order[i % len(order)]] += 1',
    '    return base',
    '',
    '_raw = os.environ.get("CNNbuddy_STAGE_LAYERS", "").strip()',
    'if _raw:',
    '    STAGE_SIZES = [int(x) for x in _raw.split(",") if x.strip()]',
    '    assert sum(STAGE_SIZES) == N_LAYERS, f"CNNbuddy_STAGE_LAYERS {STAGE_SIZES} must sum to {N_LAYERS} canvas layers"',
    '    assert len(STAGE_SIZES) == WORLD_SIZE, f"CNNbuddy_STAGE_LAYERS must list exactly one entry per node ({WORLD_SIZE})"',
    '    if RANK == 0:',
    '        print(f"Manual stage split: {STAGE_SIZES}")',
    'elif WORLD_SIZE == 1:',
    '    STAGE_SIZES = [N_LAYERS]',
    'else:',
    '    local_score = _benchmark_score()',
    '    gathered = [None] * WORLD_SIZE',
    '    dist.all_gather_object(gathered, {"rank": RANK, "score": local_score, "device": str(device)})',
    '    STAGE_SIZES = _allocate_layers(N_LAYERS, [g["score"] for g in gathered])',
    '    if RANK == 0:',
    '        for g, sz in zip(gathered, STAGE_SIZES):',
    '            print(f"node {g[\'rank\']}: score={g[\'score\']:.0f} {g[\'device\']} -> {sz} layer(s)")',
    '    assert all(n > 0 for n in STAGE_SIZES), f"Too many nodes ({WORLD_SIZE}) for {N_LAYERS} layers — fewer nodes or set CNNbuddy_STAGE_LAYERS"',
    '',
    'START = sum(STAGE_SIZES[:RANK])',
    'END = START + STAGE_SIZES[RANK]',
    '',
    'class SequentialSlice(nn.Module):',
    '    """Stage holder — submodules registered under their GLOBAL canvas layer',
    '    indices ("0", "3", …) exactly like nn.Sequential, so shard state_dict keys',
    '    are "0.weight", "3.bias", … and all node shards merge into the full model."""',
    '    def __init__(self, modules, start):',
    '        super().__init__()',
    '        self._order = []',
    '        for i, m in enumerate(modules):',
    '            name = str(start + i)',
    '            setattr(self, name, m)  # digits are valid module names (nn.Sequential does the same)',
    '            self._order.append(name)',
    '    def forward(self, x):',
    '        for k in self._order:',
    '            x = getattr(self, k)(x)',
    '        return x',
    '',
    'model = SequentialSlice(ALL[START:END], START).to(device)',
    'criterion = nn.CrossEntropyLoss()',
    'optimizer = torch.optim.Adam(model.parameters(), lr=LR) if OPTIMIZER == "adam" else torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)',
    'scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS) if LR_SCHEDULE == "cosine" else torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, EPOCHS // 3), gamma=0.1) if LR_SCHEDULE == "step" else None',
    '',
    'def send_tensor(t, dst):',
    '    t = t.detach().contiguous()',
    '    hdr = torch.zeros(6, dtype=torch.int64, device=device)',
    '    for i, d in enumerate(t.shape):',
    '        hdr[i] = d',
    '    dist.send(hdr, dst=dst)',
    '    dist.send(t, dst=dst)',
    '',
    'def recv_tensor(src):',
    '    hdr = torch.empty(6, dtype=torch.int64, device=device)',
    '    dist.recv(hdr, src=src)',
    '    shape = [int(hdr[i].item()) for i in range(6) if hdr[i] != 0]',
    '    t = torch.empty(shape, dtype=torch.float32, device=device)',
    '    dist.recv(t, src=src)',
    '    return t',
    '',
    'for epoch in range(1, EPOCHS + 1):',
    '    if WORLD_SIZE > 1:',
    '        dist.barrier()  # align epoch boundaries across nodes',
    '    model.train()',
    '    running_loss, correct, total = 0.0, 0, 0',
    '    for batch_idx, (x, y) in enumerate(loader):',
    '        x = x.to(device); y = y.to(device)',
    '        if RANK == 0:',
    '            inp = x',
    '        else:',
    '            inp = recv_tensor(RANK - 1).detach().requires_grad_(True)',
    '        out = model(inp)',
    '        is_last = RANK == WORLD_SIZE - 1',
    '        if is_last:',
    '            loss = criterion(out, y)',
    '            optimizer.zero_grad()',
    '            loss.backward()',
    '            running_loss += loss.item() * y.size(0)',
    '            correct += (out.argmax(1) == y).sum().item()',
    '            total += y.size(0)',
    '        else:',
    '            send_tensor(out, RANK + 1)',
    '            grad = recv_tensor(RANK + 1)',
    '            optimizer.zero_grad()',
    '            torch.autograd.backward(out, gradient=grad)',
    '        optimizer.step()',
    '        if RANK > 0:',
    '            send_tensor(inp.grad, RANK - 1)',
    '    if RANK == WORLD_SIZE - 1 and total:',
    '        print(f"epoch {epoch}/{EPOCHS}  loss={running_loss/total:.4f}  acc={correct/total:.4f}  (node {RANK} sees labels; others train blind)")',
    '    elif RANK == 0:',
    '        print(f"epoch {epoch}/{EPOCHS}  layers {START}..{END-1} updated")',
    '    if scheduler is not None: scheduler.step()',
    '',
    'torch.save(model.state_dict(), f"cnnbuddy_model_stage{RANK}.pt")',
    'if RANK == WORLD_SIZE - 1:',
    '    print(f"Saved cnnbuddy_model_stage0..{WORLD_SIZE - 1}.pt — one shard per node; see the reassembly block at the top")',
    'if WORLD_SIZE > 1:',
    '    dist.destroy_process_group()',
    '',
  ].join('\n')
}
