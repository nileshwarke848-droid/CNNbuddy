// CNNbuddy tool registry — the "100 tools" palette for the CNN Maker.
// Every entry is either:
//   core      → a real trainable layer (maps to the backend)
//   composite → expands into a chain of core layers when added (trainable)
//   marker    → an annotation node (Start/End/Note) — visible on canvas, ignored by training
//   action    → a shortcut that does something real (navigates, exports, saves)
//   soon      → a known-valuable tool that is not built yet (click → honest toast, never fake)
import { LayerType } from './types'
import { FAMILIES, familyColor, familyFor } from './families'

export type ToolKind = 'core' | 'composite' | 'marker' | 'action' | 'soon'
export type ToolAction = 'gamelab' | 'export_pytorch' | 'export_keras' | 'export_onnx' | 'enable_augmentation' | 'set_cosine_schedule' | 'show_gradcam' | 'open_lan_training' | 'export_script' | 'export_ddp' | 'export_pipe' | 'save' | 'guide' | 'combiner' | 'layers-editor' | 'new_project'

export interface ToolLayerSpec { type: LayerType; label: string; params: Record<string, number | string> }
export interface Tool {
  id: string
  label: string
  icon: string
  cat: string
  color: string
  desc: string
  kind: ToolKind
  badge?: 'NEW' | 'SOON' | 'BETA'
  action?: ToolAction
  creates?: ToolLayerSpec[]
  layer?: ToolLayerSpec
}

const L = (type: LayerType, label: string, params: Record<string, number | string> = {}, color = '#6366f1', icon = '🧩'): ToolLayerSpec => ({ type, label, params })
const conv = (filters: number, extra: Record<string, number | string> = {}): ToolLayerSpec => L('conv2d', 'Conv2D', { filters, kernel: 3, stride: 1, padding: 1, ...extra })
const relu = (): ToolLayerSpec => L('activation', 'ReLU', { kind: 'relu' })
const bn = (): ToolLayerSpec => L('batchnorm', 'BatchNorm', {})
const pool = (): ToolLayerSpec => L('maxpool', 'MaxPool', { size: 2, stride: 2 })
const dense = (units: number): ToolLayerSpec => L('dense', 'Dense', { units })
const flat = (): ToolLayerSpec => L('flatten', 'Flatten', {})
const drop = (rate = 0.3): ToolLayerSpec => L('dropout', 'Dropout', { rate })
const act = (kind: string, label: string): ToolLayerSpec => L('activation', label, { kind })
const gap = (): ToolLayerSpec => L('gap', 'Global Avg Pool', {})
const se = (reduction = 8): ToolLayerSpec => L('seblock', 'SE Block', { reduction })
/* the 2026 block batch — one helper each, so a tool line stays readable */
const bottleneck = (filters = 16, stride = 1): ToolLayerSpec => L('bottleneck', 'Bottleneck', { filters, stride })
const invres = (filters = 32, stride = 1, expand = 4): ToolLayerSpec => L('invertedresidual', 'Inverted Residual', { filters, stride, expand })
const spatial = (kernel = 7): ToolLayerSpec => L('spatialattention', 'Spatial Attention', { kernel })
const pad = (size = 1, kind = 'zero'): ToolLayerSpec => L('pad', 'Pad', { size, kind })
const upsample = (scale = 2, mode = 'bilinear'): ToolLayerSpec => L('upsample', 'Resize', { scale, mode })
const convT = (filters = 32, kernel = 4, stride = 2, padding = 1): ToolLayerSpec => L('convtranspose', 'Upsample Conv', { filters, kernel, stride, padding })
const shuffle = (scale = 2): ToolLayerSpec => L('pixelshuffle', 'Pixel Shuffle', { scale })
const gmax = (): ToolLayerSpec => L('globalmaxpool', 'Global Max Pool', {})
const apool = (size = 4, kind = 'avg'): ToolLayerSpec => L('adaptivepool', 'Pool to size', { size, kind })
const gnorm = (groups = 4): ToolLayerSpec => L('groupnorm', 'GroupNorm', { groups })
const adrop = (rate = 0.2): ToolLayerSpec => L('alphadropout', 'Alpha Dropout', { rate })
const noise = (std = 0.05): ToolLayerSpec => L('gaussnoise', 'Noise', { std })

// Colours come from the Scratch-style families in families.ts, so a block is the
// same colour in the toolbox, on the canvas and in the properties panel.
const C = {
  essential: '#2B2620',
  annotate: familyColor('note'),
  export: '#27734C',
  data: '#4E79A7',
  training: '#5B7FA6',
  play: '#C4632E',
  soon: '#8F887C',
}
const see = () => familyColor('conv2d')
const gate = () => familyColor('activation')
const size = () => familyColor('maxpool')
const focus = () => familyColor('seblock')
const steady = () => familyColor('batchnorm')
const holdback = () => familyColor('dropout')
const decide = () => familyColor('dense')
const stacks = () => '#6E5AA8'

/* Scratch-style drawers: each family has one colour and one plain sentence about
   what its blocks do. Non-block drawers (datasets, export…) keep their own colours. */
export interface ToolCategory { id: string; label: string; color: string; blurb: string }

const BLOCK_DRAWERS: ToolCategory[] = [
  { id: 'essentials', label: '⚡ Essentials', color: C.essential, blurb: 'Start and finish points, plus the two buttons you use most.' },
  { id: 'see', label: '🔍 Looking', color: see(), blurb: familyFor('conv2d').blurb },
  { id: 'gate', label: '⚡ Gates', color: gate(), blurb: familyFor('activation').blurb },
  { id: 'size', label: '📐 Shape & size', color: size(), blurb: familyFor('maxpool').blurb },
  { id: 'focus', label: '🎯 Attention', color: focus(), blurb: familyFor('seblock').blurb },
  { id: 'steady', label: '🧹 Steady training', color: steady(), blurb: familyFor('batchnorm').blurb },
  { id: 'holdback', label: '🎲 Hold-back', color: holdback(), blurb: familyFor('dropout').blurb },
  { id: 'decide', label: '🧠 Deciding', color: decide(), blurb: familyFor('dense').blurb },
  { id: 'stacks', label: '🧱 Ready-made stacks', color: stacks(), blurb: 'Several blocks added at once — every one of them still editable.' },
  { id: 'canvas', label: '📝 Canvas notes', color: familyColor('note'), blurb: familyFor('note').blurb },
]
const AROUND_DRAWERS: ToolCategory[] = [
  { id: 'data', label: '🗄️ Datasets', color: C.data, blurb: 'What the model learns from: the three built-ins, your own pictures, your own spreadsheet.' },
  { id: 'export', label: '📦 Export & deploy', color: C.export, blurb: 'Take your work out: code files, a trained ONNX model, your project, a multi-PC training script.' },
  { id: 'training', label: '🏋️ Training', color: C.training, blurb: 'Switches that change how a run behaves, and the panels that explain a result.' },
  { id: 'play', label: '🎮 Game Lab', color: C.play, blurb: 'Watch a network learn to play a game — the same maths, easier to see.' },
  { id: 'soon', label: '🔜 Coming soon', color: C.soon, blurb: 'Named honestly. These are not built, so they are not clickable and they never pretend to run.' },
]

export const TOOL_CATEGORIES: ToolCategory[] = [...BLOCK_DRAWERS, ...AROUND_DRAWERS]
/** The colour-coded block families only — used for the palette legend. */
export const FAMILY_DRAWERS: ToolCategory[] = FAMILIES.map((f) => ({
  id: f.id, label: `${f.icon} ${f.label}`, color: f.color, blurb: f.blurb,
}))

export const TOOLS: Tool[] = [
  /* ── Essentials ─────────────────────────────────────────── */
  { id: 'start', label: 'Start', icon: '🟢', cat: 'essentials', color: C.essential, kind: 'marker', desc: 'Entry point of the network — where images flow in', creates: [L('start', 'Start', {})] },
  { id: 'end', label: 'End', icon: '🏁', cat: 'essentials', color: C.essential, kind: 'marker', desc: 'Exit point — where the prediction comes out', creates: [L('end', 'End', {})] },
  { id: 'input', label: 'Input', icon: '📥', cat: 'essentials', color: C.essential, kind: 'marker', desc: 'The raw input image (28×28 MNIST, 64×64 your images…)', creates: [L('start', 'Input', {})] },
  { id: 'output', label: 'Output', icon: '📤', cat: 'essentials', color: C.essential, kind: 'marker', desc: 'The class scores the model produces', creates: [L('end', 'Output', {})] },
  { id: 'connector', label: 'Connection', icon: '🔗', cat: 'essentials', color: C.essential, kind: 'action', action: 'export_pytorch', desc: 'Layers are auto-wired top→bottom. Export code to see the exact data flow' },
  { id: 'new_project', label: 'New Project', icon: '➕', cat: 'essentials', color: C.essential, kind: 'action', action: 'new_project', desc: 'Clear the canvas (your saved .cnnbuddy.json stays safe)' },

  /* ── Layers (core, trainable) ───────────────────────────── */
  { id: 'conv2d', label: 'Conv2D', icon: '🔍', cat: 'see', color: see(), kind: 'core', desc: 'Learns filters — edges first, shapes later', creates: [conv(32)] },
  { id: 'conv1x1', label: 'Conv 1×1', icon: '🔬', cat: 'see', color: see(), kind: 'core', desc: 'Mixes channels without looking at neighbours', creates: [L('conv2d', 'Conv 1×1', { filters: 32, kernel: 1, stride: 1, padding: 0 })] },
  { id: 'conv_s2', label: 'Conv Stride 2', icon: '⏩', cat: 'see', color: see(), kind: 'core', desc: 'Halves spatial size — learned downscaling instead of pooling', creates: [L('conv2d', 'Conv2D', { filters: 32, kernel: 3, stride: 2, padding: 1 })] },
  { id: 'depthwise', label: 'Depthwise Conv', icon: '🌊', cat: 'see', color: see(), kind: 'composite', badge: 'NEW', desc: 'Pointwise expand → depthwise 3×3 (one filter per channel) — the MobileNet trick', creates: [L('conv2d', 'Pointwise 1×1', { filters: 16, kernel: 1, stride: 1, padding: 0 }), bn(), relu(), L('conv2d', 'Depthwise 3×3', { filters: 16, kernel: 3, stride: 1, padding: 1, groups: 16 }), bn(), relu()] },
  { id: 'dense', label: 'Dense', icon: '🧠', cat: 'decide', color: decide(), kind: 'core', desc: 'Every input connected to every output — the decision maker', creates: [dense(128)] },
  { id: 'flatten', label: 'Flatten', icon: '🧻', cat: 'size', color: size(), kind: 'core', desc: 'Grid → single list so Dense layers can consume it', creates: [flat()] },
  { id: 'batchnorm', label: 'BatchNorm', icon: '📏', cat: 'steady', color: steady(), kind: 'core', desc: 'Rescales activations — faster, stabler training', creates: [bn()] },
  { id: 'dropout', label: 'Dropout', icon: '🎲', cat: 'holdback', color: holdback(), kind: 'core', desc: 'Randomly disables neurons so the model learns general patterns', creates: [drop(0.3)] },
  { id: 'dropout2d', label: 'Dropout2D', icon: '🌫️', cat: 'holdback', color: holdback(), kind: 'core', badge: 'NEW', desc: 'Drops whole feature maps — pairs with Conv stacks', creates: [L('dropout2d', 'Dropout2D', { rate: 0.25 })] },
  { id: 'maxpool', label: 'MaxPool', icon: '🔎', cat: 'size', color: size(), kind: 'core', desc: 'Keeps the strongest signal per window, halves size', creates: [pool()] },
  { id: 'avgpool', label: 'AvgPool', icon: '🕳️', cat: 'size', color: size(), kind: 'core', badge: 'NEW', desc: 'Averages each window — smoother than MaxPool', creates: [L('avgpool', 'AvgPool', { size: 2, stride: 2 })] },
  { id: 'conv2d_8', label: 'Conv · 8 filters', icon: '🔍', cat: 'see', color: see(), kind: 'core', desc: 'Tiny filter bank for very small datasets', creates: [conv(8)] },
  { id: 'conv2d_16', label: 'Conv · 16 filters', icon: '🔍', cat: 'see', color: see(), kind: 'core', desc: 'Small filter bank for fast CPU training', creates: [conv(16)] },
  { id: 'conv2d_64', label: 'Conv · 64 filters', icon: '🔍', cat: 'see', color: see(), kind: 'core', desc: 'Medium filter bank — a solid default', creates: [conv(64)] },
  { id: 'conv2d_128', label: 'Conv · 128 filters', icon: '🔍', cat: 'see', color: see(), kind: 'core', desc: 'Large filter bank for rich features', creates: [conv(128)] },
  { id: 'conv2d_256', label: 'Conv · 256 filters', icon: '🔍', cat: 'see', color: see(), kind: 'core', desc: 'Extra-large filter bank for deep nets', creates: [conv(256)] },
  { id: 'gap', label: 'Global Average Pooling', icon: '🌐', cat: 'size', color: size(), kind: 'core', badge: 'NEW', desc: 'Turns each feature map into one number before Dense — photo models stay tiny and still train well', creates: [gap()] },
  { id: 'seblock', label: 'SE Block (channel attention)', icon: '🎚️', cat: 'focus', color: focus(), kind: 'core', badge: 'NEW', desc: 'A tiny gate scores every feature map 0–1 and turns it up or down. Shape unchanged, few parameters', creates: [se(8)] },

  /* ── Activations (core, via activation node) ─────────────── */
  { id: 'act_relu', label: 'ReLU', icon: '⚡', cat: 'gate', color: gate(), kind: 'core', desc: 'max(0, x) — the default gatekeeper', creates: [act('relu', 'ReLU')] },
  { id: 'act_leaky', label: 'Leaky ReLU', icon: '🪁', cat: 'gate', color: gate(), kind: 'core', badge: 'NEW', desc: 'Small slope for negatives — avoids dead neurons', creates: [act('leaky_relu', 'Leaky ReLU')] },
  { id: 'act_elu', label: 'ELU', icon: '🌊', cat: 'gate', color: gate(), kind: 'core', badge: 'NEW', desc: 'Smooth curve, negative saturation — stable gradients', creates: [act('elu', 'ELU')] },
  { id: 'act_selu', label: 'SELU', icon: '📏', cat: 'gate', color: gate(), kind: 'core', badge: 'NEW', desc: 'Self-normalizing — designed to work without BatchNorm', creates: [act('selu', 'SELU')] },
  { id: 'act_gelu', label: 'GELU', icon: '🧸', cat: 'gate', color: gate(), kind: 'core', badge: 'NEW', desc: 'The Transformer favorite — smooth gating', creates: [act('gelu', 'GELU')] },
  { id: 'act_swish', label: 'Swish / SiLU', icon: '🎷', cat: 'gate', color: gate(), kind: 'core', badge: 'NEW', desc: 'x · sigmoid(x) — Google’s smooth ReLU', creates: [act('silu', 'Swish')] },
  { id: 'act_mish', label: 'Mish', icon: '🌀', cat: 'gate', color: gate(), kind: 'core', badge: 'NEW', desc: 'x · tanh(softplus(x)) — strong on vision tasks', creates: [act('mish', 'Mish')] },
  { id: 'act_sigmoid', label: 'Sigmoid', icon: 'σ', cat: 'gate', color: gate(), kind: 'core', desc: 'Squashes to 0…1 — for probabilities', creates: [act('sigmoid', 'Sigmoid')] },
  { id: 'act_tanh', label: 'Tanh', icon: '〰️', cat: 'gate', color: gate(), kind: 'core', desc: 'Squashes to −1…1 — zero-centered', creates: [act('tanh', 'Tanh')] },
  { id: 'act_softmax', label: 'Softmax', icon: '🎯', cat: 'gate', color: gate(), kind: 'core', desc: 'Turns scores into probabilities summing to 1', creates: [act('softmax', 'Softmax')] },
  { id: 'act_hardtanh', label: 'Hard Tanh', icon: '📐', cat: 'gate', color: gate(), kind: 'core', badge: 'NEW', desc: 'Clipped linear — cheap approximation of tanh', creates: [act('hardtanh', 'Hard Tanh')] },
  { id: 'act_prelu', label: 'PReLU', icon: '🎚️', cat: 'gate', color: gate(), kind: 'core', badge: 'NEW', desc: 'Learnable slope for negatives', creates: [act('prelu', 'PReLU')] },

  /* ── Blocks (composites — add several layers at once) ────── */
  { id: 'blk_conv_relu', label: 'Conv + ReLU', icon: '🧱', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Filter bank then gate — the atomic unit of CNNs', creates: [conv(32), relu()] },
  { id: 'blk_conv_bn_relu', label: 'Conv + BN + ReLU', icon: '🧱', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'The modern default conv block', creates: [conv(32), bn(), relu()] },
  { id: 'blk_conv_bn_relu_pool', label: 'Conv + BN + ReLU + Pool', icon: '🧱', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Full downscaling stage', creates: [conv(32), bn(), relu(), pool()] },
  { id: 'blk_double_conv', label: 'Double Conv (VGG)', icon: '🏛️', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Conv→BN→ReLU ×2 — deeper features, same size', creates: [conv(32), bn(), relu(), conv(32), bn(), relu()] },
  { id: 'blk_double_conv_pool', label: 'Double Conv + Pool', icon: '🏛️', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'VGG block with downscaling', creates: [conv(32), bn(), relu(), conv(32), bn(), relu(), pool()] },
  { id: 'blk_triple_conv', label: 'Triple Conv', icon: '🏰', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Three conv layers — very deep features', creates: [conv(32), bn(), relu(), conv(32), bn(), relu(), conv(32), bn(), relu()] },
  { id: 'blk_vgg_a', label: 'VGG-ish · 64', icon: '🏛️', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Two 64-filter convs + pool (VGG16 style)', creates: [conv(64), bn(), relu(), conv(64), bn(), relu(), pool()] },
  { id: 'blk_vgg_b', label: 'VGG-ish · 128', icon: '🏛️', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Two 128-filter convs + pool', creates: [conv(128), bn(), relu(), conv(128), bn(), relu(), pool()] },
  { id: 'blk_vgg_c', label: 'VGG-ish · 256', icon: '🏛️', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Two 256-filter convs + pool', creates: [conv(256), bn(), relu(), conv(256), bn(), relu(), pool()] },
  { id: 'blk_depthwise_mobile', label: 'MobileNet Depthwise Block', icon: '📱', cat: 'stacks', color: stacks(), kind: 'composite', badge: 'NEW', desc: 'Pointwise expand → depthwise → pointwise — the MobileNet block', creates: [L('conv2d', 'Pointwise 1×1', { filters: 32, kernel: 1, stride: 1, padding: 0 }), bn(), relu(), L('conv2d', 'Depthwise 3×3', { filters: 32, kernel: 3, stride: 1, padding: 1, groups: 32 }), bn(), relu(), L('conv2d', 'Pointwise 1×1', { filters: 64, kernel: 1, stride: 1, padding: 0 }), bn(), relu()] },
  { id: 'blk_resnet_seq', label: 'Residual Body (sequential)', icon: '🧬', cat: 'stacks', color: stacks(), kind: 'composite', badge: 'BETA', desc: 'Conv→BN→ReLU→Conv→BN — note: skip link needs a graph builder (see suggestions)', creates: [conv(64), bn(), relu(), conv(64), bn()] },
  { id: 'blk_se_conv', label: 'Conv + BN + ReLU + SE', icon: '🎚️', cat: 'stacks', color: stacks(), kind: 'composite', badge: 'NEW', desc: 'The SENet block: find features, then learn which ones matter', creates: [conv(32), bn(), relu(), se(8)] },
  { id: 'blk_gap_head', label: 'GAP Head (photo-friendly)', icon: '🌐', cat: 'stacks', color: stacks(), kind: 'composite', badge: 'NEW', desc: 'Global Average Pooling → Dropout → Dense 10. Keeps a 64×64 photo model far under the parameter limit', creates: [gap(), drop(0.3), dense(10)] },
  { id: 'blk_stem', label: 'Stem Conv', icon: '🌱', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'First conv on raw pixels + BN + ReLU', creates: [conv(32), bn(), relu()] },
  { id: 'blk_downsample', label: 'Downsample Stage', icon: '⬇️', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Learned stride-2 halving with normalization', creates: [L('conv2d', 'Conv stride 2', { filters: 64, kernel: 3, stride: 2, padding: 1 }), bn(), relu()] },
  { id: 'blk_bn_relu', label: 'BN + ReLU', icon: '📏⚡', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Normalize then gate', creates: [bn(), relu()] },
  { id: 'blk_relu_dropout', label: 'ReLU + Dropout', icon: '⚡🎲', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Gate then regularize', creates: [relu(), drop(0.2)] },
  { id: 'blk_conv_dropout', label: 'Conv + BN + ReLU + Dropout', icon: '🧱🎲', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Conv block with built-in regularization', creates: [conv(32), bn(), relu(), drop(0.25)] },
  { id: 'blk_dense_bn', label: 'Dense + BN + ReLU', icon: '🧠📏', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Dense block that self-normalizes', creates: [dense(128), bn(), relu()] },

  /* ── Dense & heads ──────────────────────────────────────── */
  { id: 'head_classifier', label: 'Classifier Head', icon: '🎯', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Flatten → Dense 128 → Dropout → Dense 10 — ready to attach', creates: [flat(), dense(128), drop(0.3), dense(10)] },
  { id: 'head_big', label: 'Big Classifier Head', icon: '🏛️', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Flatten → 512 → 256 → Dropout → 10 for large images', creates: [flat(), dense(512), relu(), dense(256), relu(), drop(0.4), dense(10)] },
  { id: 'head_mlp_small', label: 'Small MLP Head', icon: '🧠', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Flatten → 64 → ReLU → 10 — CPU-friendly end', creates: [flat(), dense(64), relu(), dense(10)] },
  { id: 'mlp_block', label: 'MLP Block', icon: '🔗', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Dense 128 → ReLU → Dense 64 → ReLU', creates: [dense(128), relu(), dense(64), relu()] },
  { id: 'dense_256', label: 'Dense · 256', icon: '🧠', cat: 'decide', color: decide(), kind: 'core', desc: 'Wide decision layer', creates: [dense(256)] },
  { id: 'dense_512', label: 'Dense · 512', icon: '🧠', cat: 'decide', color: decide(), kind: 'core', desc: 'Extra-wide decision layer', creates: [dense(512)] },
  { id: 'dense_2048', label: 'Dense · 2048', icon: '🧠', cat: 'decide', color: decide(), kind: 'core', desc: 'Overkill width — for very rich features', creates: [dense(2048)] },
  { id: 'dense_10', label: 'Dense · 10 (classes)', icon: '🔢', cat: 'decide', color: decide(), kind: 'core', desc: 'Ten outputs — matches MNIST/CIFAR classes', creates: [dense(10)] },

  /* ── Pooling ─────────────────────────────────────────────── */
  { id: 'maxpool_3', label: 'MaxPool 3×3', icon: '🔎', cat: 'size', color: size(), kind: 'core', desc: 'Wider window — aggressive shrink', creates: [L('maxpool', 'MaxPool', { size: 3, stride: 2 })] },
  { id: 'maxpool_4', label: 'MaxPool 4×4 · stride 4', icon: '🔎', cat: 'size', color: size(), kind: 'core', desc: 'Quarter the size in one step', creates: [L('maxpool', 'MaxPool', { size: 4, stride: 4 })] },
  { id: 'avgpool_2', label: 'AvgPool 2×2', icon: '🕳️', cat: 'size', color: size(), kind: 'core', desc: 'Gentle averaging shrink', creates: [L('avgpool', 'AvgPool', { size: 2, stride: 2 })] },
  { id: 'avgpool_4', label: 'AvgPool 4×4', icon: '🕳️', cat: 'size', color: size(), kind: 'core', desc: 'Aggressive averaging shrink', creates: [L('avgpool', 'AvgPool', { size: 4, stride: 4 })] },
  { id: 'gap_pool', label: 'Global Average Pooling', icon: '🌐', cat: 'size', color: size(), kind: 'core', badge: 'NEW', desc: 'Pool everything at once — the modern alternative to Flatten', creates: [gap()] },
  { id: 'gap_dense10', label: 'GAP → Dense (classes)', icon: '🌐', cat: 'stacks', color: stacks(), kind: 'composite', badge: 'NEW', desc: 'Global average pooling straight into the answer layer — smallest head that still works on photos', creates: [gap(), dense(10)] },

  /* ── Regularization ─────────────────────────────────────── */
  { id: 'drop_02', label: 'Dropout · 0.2', icon: '🎲', cat: 'holdback', color: holdback(), kind: 'core', desc: 'Light regularization', creates: [drop(0.2)] },
  { id: 'drop_04', label: 'Dropout · 0.4', icon: '🎲', cat: 'holdback', color: holdback(), kind: 'core', desc: 'Medium regularization', creates: [drop(0.4)] },
  { id: 'drop_05', label: 'Dropout · 0.5', icon: '🎲', cat: 'holdback', color: holdback(), kind: 'core', desc: 'Strong regularization — small datasets', creates: [drop(0.5)] },
  { id: 'drop2d_025', label: 'Dropout2D · 0.25', icon: '🌫️', cat: 'holdback', color: holdback(), kind: 'core', desc: 'Spatial dropout for conv stacks', creates: [L('dropout2d', 'Dropout2D', { rate: 0.25 })] },

  /* ── Annotate (markers, never trained) ───────────────────── */
  { id: 'note', label: 'Sticky Note', icon: '📝', cat: 'canvas', color: C.annotate, kind: 'marker', desc: 'Pin a comment on the canvas — ignored by training', creates: [L('note', 'Note', { text: 'Write something…' })] },
  { id: 'flag_idea', label: 'Idea Flag', icon: '🚩', cat: 'canvas', color: C.annotate, kind: 'marker', desc: 'Mark a spot to revisit', creates: [L('note', 'Idea', {})] },
  { id: 'milestone', label: 'Milestone', icon: '📍', cat: 'canvas', color: C.annotate, kind: 'marker', desc: 'Checkpoint marker in a long architecture', creates: [L('note', 'Milestone', {})] },
  { id: 'pin', label: 'Pin', icon: '📌', cat: 'canvas', color: C.annotate, kind: 'marker', desc: 'Anchor an important layer', creates: [L('note', 'Pinned', {})] },

  /* ── Datasets (advisory — open the dataset panel) ────────── */
  { id: 'ds_mnist', label: 'MNIST Digits', icon: '🖼️', cat: 'data', color: C.data, kind: 'action', action: 'guide', desc: '70k handwritten digits — pick it in the Dataset panel' },
  { id: 'ds_fashion', label: 'Fashion-MNIST', icon: '👕', cat: 'data', color: C.data, kind: 'action', action: 'guide', desc: 'Clothes instead of digits — same shape as MNIST' },
  { id: 'ds_cifar', label: 'CIFAR-10 Photos', icon: '📷', cat: 'data', color: C.data, kind: 'action', action: 'guide', desc: '60k color photos — the real test' },
  { id: 'ds_custom', label: 'Your Images (ZIP/folder)', icon: '📁', cat: 'data', color: C.data, kind: 'action', action: 'guide', desc: 'One subfolder per class — upload in the Dataset panel' },
  { id: 'ds_csv', label: 'Your CSV', icon: '📊', cat: 'data', color: C.data, kind: 'action', action: 'guide', desc: 'Pick the answer column, and whether it is a category or a number — your canvas blocks are used' },
  { id: 'ds_combiner', label: 'Pre-made Models', icon: '🧬', cat: 'data', color: C.data, kind: 'action', action: 'combiner', desc: 'Start from a pre-made architecture in the Combiner' },

  /* ── Export & deploy (advisory actions) ───────────────────── */
  { id: 'exp_pytorch', label: 'Export PyTorch .py', icon: '🐍', cat: 'export', color: C.export, kind: 'action', action: 'export_pytorch', desc: 'Ready-to-run PyTorch file with your architecture' },
  { id: 'exp_keras', label: 'Export Keras .py', icon: '🚀', cat: 'export', color: C.export, kind: 'action', action: 'export_keras', desc: 'Same model for the Keras/TensorFlow ecosystem' },
  { id: 'exp_onnx', label: 'Export trained model .onnx', icon: '🔗', cat: 'export', color: C.export, kind: 'action', action: 'export_onnx', desc: 'Download a checked ONNX inference graph from the trained weights (backend required)' },
  { id: 'exp_script', label: 'Export Train Script .py', icon: '🏋️', cat: 'export', color: C.export, kind: 'action', action: 'export_script', desc: 'Runnable training script — your layers plus the Train-panel settings, baked in' },
  { id: 'exp_ddp', label: 'Export DDP Train Script .py', icon: '🌐', cat: 'export', color: C.export, kind: 'action', action: 'export_ddp', desc: 'Multi-PC training over your LAN: 2–5 nodes, torchrun + DistributedDataParallel, data never leaves each node' },
  { id: 'exp_pipe', label: 'Export Pipeline Train Script .py', icon: '🧩', cat: 'export', color: C.export, kind: 'action', action: 'export_pipe', desc: 'Model split across PCs — each node builds only its layers; split is auto-benchmarked per PC (weak PCs → fewer layers), overridable via CNNbuddy_STAGE_LAYERS. Weights, grads and optimizer state divided' },
  { id: 'exp_save', label: 'Save Project .json', icon: '💾', cat: 'export', color: C.export, kind: 'action', action: 'save', desc: 'Download your project — re-import any time' },
  { id: 'exp_inspect', label: 'Inspect in Layers Editor', icon: '🧱', cat: 'export', color: C.export, kind: 'action', action: 'layers-editor', desc: 'Open the table editor to tweak and reorder' },

  /* ── Game Lab ─────────────────────────────────────────────── */
  { id: 'game_lab', label: 'Star Catcher Arena', icon: '🎮', cat: 'play', color: C.play, kind: 'action', action: 'gamelab', desc: 'Watch a CNN learn to play — opens the Game Lab' },
  { id: 'rl_dqn', label: 'DQN Agent', icon: '🤖', cat: 'play', color: C.play, kind: 'action', action: 'gamelab', desc: 'The reinforcement-learning brain behind Star Catcher' },
  { id: 'rl_export', label: 'Export RL Policy', icon: '📦', cat: 'play', color: C.play, kind: 'action', action: 'gamelab', desc: 'PyTorch/Keras export of the trained policy lives in Game Lab' },

  /* ── Coming soon (visible, honest, never fake) ────────────── */
  { id: 'blk_resblock', label: 'Residual Block', icon: '🧬', cat: 'see', color: see(), kind: 'core', badge: 'NEW', desc: 'Skip connection — two convs that learn a correction, not the whole picture', creates: [L('resblock', 'Residual Block', { filters: 32, stride: 1 })] },
  { id: 'blk_conv_unit', label: 'Conv → BatchNorm → ReLU', icon: '🧱', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'A common, compatible image-feature unit. Inserts three editable blocks.', creates: [conv(32), bn(), relu()] },
  { id: 'blk_dense_head', label: 'Small Dense Head', icon: '🧠', cat: 'stacks', color: stacks(), kind: 'composite', desc: 'Flatten → Dense → ReLU → Dropout. Add after convolution features; choose output width for your task.', creates: [flat(), dense(64), relu(), drop(0.2)] },
  { id: 'soon_inception', label: 'Inception Block', icon: '🔺', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Parallel branches — needs multi-path execution' },
  { id: 'soon_unet', label: 'U-Net', icon: '🏥', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Encoder/decoder with skips — segmentation' },
  { id: 'soon_transformer', label: 'Transformer Block', icon: '🧩', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Self-attention layers for vision transformers' },
  { id: 'soon_lstm', label: 'LSTM', icon: '🔁', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'For sequences — text, time series' },
  { id: 'soon_gru', label: 'GRU', icon: '🔂', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Lighter recurrent unit' },
  { id: 'soon_freeze', label: 'Freeze Layers', icon: '🧊', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Transfer learning — train head only' },
  { id: 'train_augment', label: 'Enable image augmentation', icon: '🔄', cat: 'training', color: C.training, kind: 'action', action: 'enable_augmentation', badge: 'NEW', desc: 'Turn on random transforms for your custom image training split' },
  { id: 'train_lr_schedule', label: 'Use cosine LR schedule', icon: '📉', cat: 'training', color: C.training, kind: 'action', action: 'set_cosine_schedule', badge: 'NEW', desc: 'Gradually reduce the learning rate with cosine decay during training' },
  { id: 'train_gradcam', label: 'Explain a prediction (Grad-CAM)', icon: '🔥', cat: 'training', color: C.training, kind: 'action', action: 'show_gradcam', desc: 'Open the existing Grad-CAM panel to visualize image regions that influenced a CNN prediction' },
  { id: 'train_lan_group', label: 'LAN Group Training (Beta)', icon: '👥', cat: 'training', color: C.training, kind: 'action', action: 'open_lan_training', badge: 'BETA', desc: 'Open opt-in CPU DDP with consent on a trusted private network; not public-internet P2P' },
  { id: 'soon_distill', label: 'Distillation', icon: '🍶', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Compress a big model into a tiny one' },
  { id: 'soon_prune', label: 'Pruning', icon: '✂️', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Remove dead weights safely' },
  { id: 'soon_ensemble', label: 'Ensemble', icon: '🎼', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Train several, vote together' },
  { id: 'soon_hyperopt', label: 'Hyperparameter Sweep', icon: '🎛️', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Auto search over lr / batch / architecture' },
  { id: 'soon_tflite', label: 'TFLite Export', icon: '🤖', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'For Android on-device inference' },
  { id: 'soon_coreml', label: 'CoreML Export', icon: '🍎', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'For iPhone / macOS on-device inference' },

  /* ── the 2026 block batch — every one trains, exports and predicts ────────
     Grouped the way Scratch groups blocks: one colour per family, and the
     family is the job the block does, not the file it came from.            */

  /* Looking (blue) */
  { id: 'pad', label: 'Pad', icon: '🖼️', cat: 'see', color: see(), kind: 'core', badge: 'NEW', desc: 'Adds a border of pixels so a Conv can keep the picture the same size', creates: [pad(1, 'zero')] },
  { id: 'pad_reflect', label: 'Pad (mirrored edge)', icon: '🪞', cat: 'see', color: see(), kind: 'core', badge: 'NEW', desc: 'Border made by mirroring the edge of the picture — often gentler than zeros', creates: [pad(1, 'reflect')] },
  { id: 'bottleneck', label: 'Bottleneck', icon: '🍾', cat: 'see', color: see(), kind: 'core', badge: 'NEW', desc: 'Squeeze to fewer channels, look 3×3, expand to four times as many, then add the input back — a real skip connection', creates: [bottleneck(16, 1)] },
  { id: 'bottleneck_s2', label: 'Bottleneck · halves size', icon: '🍾', cat: 'see', color: see(), kind: 'core', badge: 'NEW', desc: 'The same block with stride 2, so it also halves the picture', creates: [bottleneck(16, 2)] },
  { id: 'invertedresidual', label: 'Inverted Residual', icon: '🔁', cat: 'see', color: see(), kind: 'core', badge: 'NEW', desc: 'MobileNetV2 block: widen, look at each channel on its own, squeeze back down', creates: [invres(32, 1, 4)] },
  { id: 'invertedresidual_s2', label: 'Inverted Residual · halves size', icon: '🔁', cat: 'see', color: see(), kind: 'core', badge: 'NEW', desc: 'The same block with stride 2 — the standard way a MobileNet shrinks a picture', creates: [invres(32, 2, 4)] },

  /* Shape & size (orange) */
  { id: 'globalmaxpool', label: 'Global Max Pool', icon: '🏆', cat: 'size', color: size(), kind: 'core', badge: 'NEW', desc: 'Keeps the single strongest value from each feature map — the result is already a list, so no Flatten needed', creates: [gmax()] },
  { id: 'adaptivepool', label: 'Pool to size', icon: '📐', cat: 'size', color: size(), kind: 'core', badge: 'NEW', desc: 'Shrinks to exactly the size you ask for, whatever size came in — handy before a Dense', creates: [apool(4, 'avg')] },
  { id: 'adaptivepool_max', label: 'Pool to size (strongest)', icon: '📐', cat: 'size', color: size(), kind: 'core', badge: 'NEW', desc: 'Same idea, but keeps the strongest value in each window instead of the average', creates: [apool(4, 'max')] },
  { id: 'upsample', label: 'Resize ×2', icon: '🔎', cat: 'size', color: size(), kind: 'core', badge: 'NEW', desc: 'Makes the picture twice as big without learning anything — nearest copies pixels, bilinear blends them', creates: [upsample(2, 'bilinear')] },
  { id: 'upsample_nearest', label: 'Resize ×2 (copy pixels)', icon: '🔎', cat: 'size', color: size(), kind: 'core', badge: 'NEW', desc: 'Each pixel becomes a 2×2 square of the same value — sharp edges, blocky look', creates: [upsample(2, 'nearest')] },
  { id: 'convtranspose', label: 'Upsample Conv', icon: '🖨️', cat: 'size', color: size(), kind: 'core', badge: 'NEW', desc: 'Learned growing: each pixel becomes a small patch, so the network decides what the extra detail is', creates: [convT(32, 4, 2, 1)] },
  { id: 'pixelshuffle', label: 'Pixel Shuffle', icon: '🧩', cat: 'size', color: size(), kind: 'core', badge: 'NEW', desc: 'Turns channels into pixels — a bigger picture with no blur and nothing extra to learn. Needs channels divisible by 4', creates: [shuffle(2)] },

  /* Attention (pink) */
  { id: 'spatialattention', label: 'Spatial Attention', icon: '🎯', cat: 'focus', color: focus(), kind: 'core', badge: 'NEW', desc: 'Where to look: one 0-1 mask per picture, so the important places stand out. (The SE Block decides which feature to trust — this one decides which spot.)', creates: [spatial(7)] },
  { id: 'spatialattention_3', label: 'Spatial Attention · fine', icon: '🎯', cat: 'focus', color: focus(), kind: 'core', badge: 'NEW', desc: 'A 3×3 mask — looks at close neighbours only', creates: [spatial(3)] },

  /* Steady training (green) */
  { id: 'groupnorm', label: 'GroupNorm', icon: '🧮', cat: 'steady', color: steady(), kind: 'core', badge: 'NEW', desc: 'Like BatchNorm, but it rescales a few channels at a time — steadier when the batch is tiny', creates: [gnorm(4)] },

  /* Hold-back (gold) */
  { id: 'alphadropout', label: 'Alpha Dropout', icon: '🅰️', cat: 'holdback', color: holdback(), kind: 'core', badge: 'NEW', desc: 'Dropout that keeps the average and the spread — the pair for a SELU gate', creates: [adrop(0.2)] },
  { id: 'gaussnoise', label: 'Noise', icon: '🌫️', cat: 'holdback', color: holdback(), kind: 'core', badge: 'NEW', desc: 'A little random fuzz while training only, so the model stops relying on exact pixels', creates: [noise(0.05)] },
  { id: 'gaussnoise_strong', label: 'Noise · strong', icon: '🌫️', cat: 'holdback', color: holdback(), kind: 'core', badge: 'NEW', desc: 'More fuzz (0.15) — for a small dataset where memorising is the risk', creates: [noise(0.15)] },

  /* Ready-made stacks that use the new blocks */
  { id: 'blk_cbam', label: 'Attention pair (CBAM)', icon: '🎯', cat: 'stacks', color: stacks(), kind: 'composite', badge: 'NEW', desc: 'Which feature to trust, then where to look — the pair researchers call CBAM', creates: [se(8), spatial(7)] },
  { id: 'blk_mbv2_stage', label: 'MobileNetV2 stage', icon: '🔁', cat: 'stacks', color: stacks(), kind: 'composite', badge: 'NEW', desc: 'Two inverted residual blocks: halve the size, then refine it', creates: [invres(32, 2, 4), invres(32, 1, 4)] },
  { id: 'blk_resnet_bottleneck_stage', label: 'Bottleneck stage', icon: '🍾', cat: 'stacks', color: stacks(), kind: 'composite', badge: 'NEW', desc: 'Two bottleneck blocks — how a deep ResNet is actually built', creates: [bottleneck(16, 1), bottleneck(16, 1)] },
  { id: 'blk_decoder_step', label: 'Growing step (decoder)', icon: '🖨️', cat: 'stacks', color: stacks(), kind: 'composite', badge: 'NEW', desc: 'Upsample Conv → GroupNorm → ReLU: the doubling step of a U-Net style decoder', creates: [convT(32, 4, 2, 1), gnorm(4), relu()] },
  { id: 'blk_selu_pair', label: 'SELU + Alpha Dropout', icon: '🅰️', cat: 'stacks', color: stacks(), kind: 'composite', badge: 'NEW', desc: 'The self-normalising pair — they keep their own average and spread, so no BatchNorm needed', creates: [act('selu', 'SELU'), adrop(0.2)] },
  { id: 'blk_noise_stem', label: 'Noise-first stem', icon: '🌫️', cat: 'stacks', color: stacks(), kind: 'composite', badge: 'NEW', desc: 'Noise → Conv → GroupNorm → ReLU: harden the very first look at a picture', creates: [noise(0.05), conv(32), gnorm(4), relu()] },
  { id: 'blk_gap_max_head', label: 'Global Max → Dense', icon: '🏆', cat: 'stacks', color: stacks(), kind: 'composite', badge: 'NEW', desc: 'Keep only the strongest value per feature map, then answer — a tiny head that suits sparse clues', creates: [gmax(), dense(10)] },
]

export const TOOL_COUNT = TOOLS.length

/** Presets shown in the Combiner (pre-made chains of core layers). */
export interface PresetModel {
  id: string
  name: string
  tagline: string
  icon: string
  layers: ToolLayerSpec[]
}

export const PRESET_MODELS: PresetModel[] = [
  { id: 'starter_cnn', name: 'Starter CNN', tagline: 'The classic two-block digits learner — great first train', icon: '🌱',
    layers: [conv(32), act('relu', 'ReLU'), pool(), conv(64), act('relu', 'ReLU'), pool(), flat(), dense(128), drop(0.3), dense(10)] },
  { id: 'vgg_ish', name: 'VGG-ish Block', tagline: 'Double convs per scale, VGG16 flavour', icon: '🏛️',
    layers: [conv(64), bn(), relu(), conv(64), bn(), relu(), pool(), conv(128), bn(), relu(), conv(128), bn(), relu(), pool(), flat(), dense(256), drop(0.4), dense(10)] },
  { id: 'double_conv_stack', name: 'Double Trouble', tagline: 'Two Double-Conv stages — rich features, still trains on CPU', icon: '🏗️',
    layers: [conv(32), bn(), relu(), conv(32), bn(), relu(), pool(), conv(64), bn(), relu(), conv(64), bn(), relu(), pool(), flat(), dense(128), dense(10)] },
  { id: 'deep_cnn', name: 'Deep Dive', tagline: 'Three downscaling stages — needs patience, rewards it', icon: '🌊',
    layers: [conv(32), bn(), relu(), pool(), conv(64), bn(), relu(), pool(), conv(128), bn(), relu(), pool(), flat(), dense(256), relu(), dense(10)] },
  { id: 'tiny_fast', name: 'Tiny & Fast', tagline: 'Minimal model for smoke tests and weak machines', icon: '🐇',
    layers: [conv(16), relu(), pool(), flat(), dense(64), relu(), dense(10)] },
  { id: 'bn_heavy', name: 'BN-Heavy Stabilizer', tagline: 'BatchNorm everywhere — when training feels unstable', icon: '📏',
    layers: [conv(32), bn(), relu(), bn(), pool(), conv(64), bn(), relu(), bn(), pool(), flat(), dense(128), bn(), relu(), dense(10)] },
  { id: 'bottlenecked', name: 'Bottleneck Runner', tagline: '1×1 → 3×3 → 1×1 twice — efficient deep stack', icon: '🍾',
    layers: [L('conv2d', 'Conv 1×1', { filters: 32, kernel: 1, stride: 1, padding: 0 }), bn(), relu(), conv(32), bn(), relu(), L('conv2d', 'Conv 1×1', { filters: 32, kernel: 1, stride: 1, padding: 0 }), bn(), relu(), pool(), L('conv2d', 'Conv 1×1', { filters: 64, kernel: 1, stride: 1, padding: 0 }), bn(), relu(), conv(64), bn(), relu(), L('conv2d', 'Conv 1×1', { filters: 64, kernel: 1, stride: 1, padding: 0 }), bn(), relu(), pool(), flat(), dense(128), dense(10)] },
  { id: 'resnet_mini', name: 'ResNet Mini', tagline: 'Residual blocks with skip connections — the deep-learning breakthrough, CPU-friendly', icon: '🧬',
    layers: [conv(16), act('relu', 'ReLU'), L('resblock', 'Residual Block', { filters: 32, stride: 1 }), L('resblock', 'Residual Block', { filters: 64, stride: 2 }), flat(), dense(128), drop(0.3), dense(10)] },
  { id: 'depthwise_mobile', name: 'MobileNet Mini', tagline: 'Depthwise + pointwise — phone-fast inference', icon: '📱',
    layers: [L('conv2d', 'Pointwise 1×1', { filters: 16, kernel: 1, stride: 1, padding: 0 }), bn(), relu(), L('conv2d', 'Depthwise 3×3', { filters: 16, kernel: 3, stride: 1, padding: 1, groups: 16 }), bn(), relu(), pool(), L('conv2d', 'Pointwise 1×1', { filters: 32, kernel: 1, stride: 1, padding: 0 }), bn(), relu(), L('conv2d', 'Depthwise 3×3', { filters: 32, kernel: 3, stride: 1, padding: 1, groups: 32 }), bn(), relu(), pool(), flat(), dense(10)] },
  { id: 'mlp_classic', name: 'Classic MLP', tagline: 'No convolutions at all — a strong baseline for digits', icon: '🔗',
    layers: [flat(), dense(256), relu(), dense(128), relu(), drop(0.3), dense(10)] },
  { id: 'photo_gap', name: 'Photo-Ready (GAP)', tagline: 'For your own 64×64 photos: Global Average Pooling instead of Flatten, so it stays under the parameter limit', icon: '🌐',
    layers: [conv(32), bn(), relu(), pool(), conv(64), bn(), relu(), pool(), conv(128), bn(), relu(), gap(), drop(0.3), dense(10)] },
  { id: 'senet_mini', name: 'SE-Net Mini', tagline: 'Channel attention after each stage — small cost, usually a real accuracy gain', icon: '🎚️',
    layers: [conv(32), bn(), relu(), se(8), pool(), conv(64), bn(), relu(), se(8), pool(), conv(128), bn(), relu(), gap(), drop(0.3), dense(10)] },
  { id: 'resnet_bottleneck', name: 'Bottleneck ResNet', tagline: 'Real skip connections, the way ResNet-50 is built — deep but CPU-friendly', icon: '🍾',
    layers: [conv(16), bn(), relu(), bottleneck(16, 1), bottleneck(16, 2), conv(64), bn(), relu(), gap(), drop(0.3), dense(10)] },
  { id: 'mobilenet_v2', name: 'MobileNetV2 Mini', tagline: 'Inverted residual blocks only — phone-fast, and far fewer parameters than a plain stack', icon: '🔁',
    layers: [conv(16), bn(), relu(), invres(16, 1, 4), invres(32, 2, 4), invres(64, 2, 4), gap(), dense(10)] },
  { id: 'attention_cnn', name: 'Attention CNN (CBAM)', tagline: 'Which feature to trust, then where to look — usually a small real gain for a small cost', icon: '🎯',
    layers: [conv(32), bn(), relu(), se(8), spatial(7), pool(), conv(64), bn(), relu(), se(8), spatial(7), gap(), drop(0.3), dense(10)] },
  { id: 'noise_hardened', name: 'Noise-Hardened Starter', tagline: 'The classic starter with a little training-only fuzz, so it learns patterns instead of pixels', icon: '🌫️',
    layers: [noise(0.05), conv(32), bn(), relu(), pool(), conv(64), bn(), relu(), pool(), gap(), drop(0.3), dense(10)] },
  { id: 'grow_back', name: 'Grow-Back Decoder', tagline: 'Shrinks, then grows again with a learned Upsample Conv — the shape of a U-Net, minus the skips', icon: '🖨️',
    layers: [conv(32), bn(), relu(), pool(), conv(64), bn(), relu(), convT(32, 4, 2, 1), bn(), relu(), gap(), dense(10)] },
  { id: 'groupnorm_steady', name: 'GroupNorm Steady', tagline: 'GroupNorm instead of BatchNorm — for tiny batches, where BatchNorm gets noisy', icon: '🧮',
    layers: [conv(32), gnorm(4), relu(), pool(), conv(64), gnorm(4), relu(), pool(), gap(), drop(0.3), dense(10)] },
]
