// CNNbuddy tool registry — the "100 tools" palette for the CNN Maker.
// Every entry is either:
//   core      → a real trainable layer (maps to the backend)
//   composite → expands into a chain of core layers when added (trainable)
//   marker    → an annotation node (Start/End/Note) — visible on canvas, ignored by training
//   action    → a shortcut that does something real (navigates, exports, saves)
//   soon      → a known-valuable tool that is not built yet (click → honest toast, never fake)
import { LayerType } from './types'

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

// Group colors (Tableau-ish, harmonized with the LAYER_META palette)
const C = {
  essential: '#2B2620',
  layer: '#7c3aed',
  activation: '#f59e0b',
  pooling: '#06b6d4',
  block: '#0E8A6D',
  regularizer: '#ef4444',
  dense: '#ec4899',
  annotate: '#84690F',
  export: '#27734C',
  data: '#4E79A7',
  play: '#C4632E',
  soon: '#8F887C',
}

export const TOOL_CATEGORIES: { id: string; label: string }[] = [
  { id: 'essentials', label: '⚡ Essentials' },
  { id: 'layers', label: '🧱 Layers' },
  { id: 'activations', label: '⚡ Activations' },
  { id: 'blocks', label: '🧩 Blocks (expand on add)' },
  { id: 'dense', label: '🧠 Dense & Heads' },
  { id: 'pooling', label: '🔽 Pooling' },
  { id: 'regularizer', label: '🛡️ Regularization' },
  { id: 'annotate', label: '📝 Annotate' },
  { id: 'data', label: '🗄️ Datasets' },
  { id: 'export', label: '📦 Export & Deploy' },
  { id: 'play', label: '🎮 Game Lab' },
  { id: 'training', label: '🏋️ Training' },
  { id: 'soon', label: '🔜 Coming soon (not fake, not clickable)' },
]

export const TOOLS: Tool[] = [
  /* ── Essentials ─────────────────────────────────────────── */
  { id: 'start', label: 'Start', icon: '🟢', cat: 'essentials', color: C.essential, kind: 'marker', desc: 'Entry point of the network — where images flow in', creates: [L('start', 'Start', {})] },
  { id: 'end', label: 'End', icon: '🏁', cat: 'essentials', color: C.essential, kind: 'marker', desc: 'Exit point — where the prediction comes out', creates: [L('end', 'End', {})] },
  { id: 'input', label: 'Input', icon: '📥', cat: 'essentials', color: C.essential, kind: 'marker', desc: 'The raw input image (28×28 MNIST, 64×64 your images…)', creates: [L('start', 'Input', {})] },
  { id: 'output', label: 'Output', icon: '📤', cat: 'essentials', color: C.essential, kind: 'marker', desc: 'The class scores the model produces', creates: [L('end', 'Output', {})] },
  { id: 'connector', label: 'Connection', icon: '🔗', cat: 'essentials', color: C.essential, kind: 'action', action: 'export_pytorch', desc: 'Layers are auto-wired top→bottom. Export code to see the exact data flow' },
  { id: 'new_project', label: 'New Project', icon: '➕', cat: 'essentials', color: C.essential, kind: 'action', action: 'new_project', desc: 'Clear the canvas (your saved .cnnbuddy.json stays safe)' },

  /* ── Layers (core, trainable) ───────────────────────────── */
  { id: 'conv2d', label: 'Conv2D', icon: '🔍', cat: 'layers', color: C.layer, kind: 'core', desc: 'Learns filters — edges first, shapes later', creates: [conv(32)] },
  { id: 'conv1x1', label: 'Conv 1×1', icon: '🔬', cat: 'layers', color: C.layer, kind: 'core', desc: 'Mixes channels without looking at neighbours', creates: [L('conv2d', 'Conv 1×1', { filters: 32, kernel: 1, stride: 1, padding: 0 })] },
  { id: 'conv_s2', label: 'Conv Stride 2', icon: '⏩', cat: 'layers', color: C.layer, kind: 'core', desc: 'Halves spatial size — learned downscaling instead of pooling', creates: [L('conv2d', 'Conv2D', { filters: 32, kernel: 3, stride: 2, padding: 1 })] },
  { id: 'depthwise', label: 'Depthwise Conv', icon: '🌊', cat: 'layers', color: C.layer, kind: 'composite', badge: 'NEW', desc: 'Pointwise expand → depthwise 3×3 (one filter per channel) — the MobileNet trick', creates: [L('conv2d', 'Pointwise 1×1', { filters: 16, kernel: 1, stride: 1, padding: 0 }), bn(), relu(), L('conv2d', 'Depthwise 3×3', { filters: 16, kernel: 3, stride: 1, padding: 1, groups: 16 }), bn(), relu()] },
  { id: 'dense', label: 'Dense', icon: '🧠', cat: 'layers', color: C.dense, kind: 'core', desc: 'Every input connected to every output — the decision maker', creates: [dense(128)] },
  { id: 'flatten', label: 'Flatten', icon: '🧻', cat: 'layers', color: C.layer, kind: 'core', desc: 'Grid → single list so Dense layers can consume it', creates: [flat()] },
  { id: 'batchnorm', label: 'BatchNorm', icon: '📏', cat: 'layers', color: C.regularizer, kind: 'core', desc: 'Rescales activations — faster, stabler training', creates: [bn()] },
  { id: 'dropout', label: 'Dropout', icon: '🎲', cat: 'layers', color: C.regularizer, kind: 'core', desc: 'Randomly disables neurons so the model learns general patterns', creates: [drop(0.3)] },
  { id: 'dropout2d', label: 'Dropout2D', icon: '🌫️', cat: 'layers', color: C.regularizer, kind: 'core', badge: 'NEW', desc: 'Drops whole feature maps — pairs with Conv stacks', creates: [L('dropout2d', 'Dropout2D', { rate: 0.25 })] },
  { id: 'maxpool', label: 'MaxPool', icon: '🔎', cat: 'layers', color: C.pooling, kind: 'core', desc: 'Keeps the strongest signal per window, halves size', creates: [pool()] },
  { id: 'avgpool', label: 'AvgPool', icon: '🕳️', cat: 'layers', color: C.pooling, kind: 'core', badge: 'NEW', desc: 'Averages each window — smoother than MaxPool', creates: [L('avgpool', 'AvgPool', { size: 2, stride: 2 })] },
  { id: 'conv2d_8', label: 'Conv · 8 filters', icon: '🔍', cat: 'layers', color: C.layer, kind: 'core', desc: 'Tiny filter bank for very small datasets', creates: [conv(8)] },
  { id: 'conv2d_16', label: 'Conv · 16 filters', icon: '🔍', cat: 'layers', color: C.layer, kind: 'core', desc: 'Small filter bank for fast CPU training', creates: [conv(16)] },
  { id: 'conv2d_64', label: 'Conv · 64 filters', icon: '🔍', cat: 'layers', color: C.layer, kind: 'core', desc: 'Medium filter bank — a solid default', creates: [conv(64)] },
  { id: 'conv2d_128', label: 'Conv · 128 filters', icon: '🔍', cat: 'layers', color: C.layer, kind: 'core', desc: 'Large filter bank for rich features', creates: [conv(128)] },
  { id: 'conv2d_256', label: 'Conv · 256 filters', icon: '🔍', cat: 'layers', color: C.layer, kind: 'core', desc: 'Extra-large filter bank for deep nets', creates: [conv(256)] },
  { id: 'gap', label: 'Global Average Pooling', icon: '🌐', cat: 'layers', color: C.pooling, kind: 'core', badge: 'NEW', desc: 'Turns each feature map into one number before Dense — photo models stay tiny and still train well', creates: [gap()] },
  { id: 'seblock', label: 'SE Block (channel attention)', icon: '🎚️', cat: 'layers', color: C.block, kind: 'core', badge: 'NEW', desc: 'A tiny gate scores every feature map 0–1 and turns it up or down. Shape unchanged, few parameters', creates: [se(8)] },

  /* ── Activations (core, via activation node) ─────────────── */
  { id: 'act_relu', label: 'ReLU', icon: '⚡', cat: 'activations', color: C.activation, kind: 'core', desc: 'max(0, x) — the default gatekeeper', creates: [act('relu', 'ReLU')] },
  { id: 'act_leaky', label: 'Leaky ReLU', icon: '🪁', cat: 'activations', color: C.activation, kind: 'core', badge: 'NEW', desc: 'Small slope for negatives — avoids dead neurons', creates: [act('leaky_relu', 'Leaky ReLU')] },
  { id: 'act_elu', label: 'ELU', icon: '🌊', cat: 'activations', color: C.activation, kind: 'core', badge: 'NEW', desc: 'Smooth curve, negative saturation — stable gradients', creates: [act('elu', 'ELU')] },
  { id: 'act_selu', label: 'SELU', icon: '📏', cat: 'activations', color: C.activation, kind: 'core', badge: 'NEW', desc: 'Self-normalizing — designed to work without BatchNorm', creates: [act('selu', 'SELU')] },
  { id: 'act_gelu', label: 'GELU', icon: '🧸', cat: 'activations', color: C.activation, kind: 'core', badge: 'NEW', desc: 'The Transformer favorite — smooth gating', creates: [act('gelu', 'GELU')] },
  { id: 'act_swish', label: 'Swish / SiLU', icon: '🎷', cat: 'activations', color: C.activation, kind: 'core', badge: 'NEW', desc: 'x · sigmoid(x) — Google’s smooth ReLU', creates: [act('silu', 'Swish')] },
  { id: 'act_mish', label: 'Mish', icon: '🌀', cat: 'activations', color: C.activation, kind: 'core', badge: 'NEW', desc: 'x · tanh(softplus(x)) — strong on vision tasks', creates: [act('mish', 'Mish')] },
  { id: 'act_sigmoid', label: 'Sigmoid', icon: 'σ', cat: 'activations', color: C.activation, kind: 'core', desc: 'Squashes to 0…1 — for probabilities', creates: [act('sigmoid', 'Sigmoid')] },
  { id: 'act_tanh', label: 'Tanh', icon: '〰️', cat: 'activations', color: C.activation, kind: 'core', desc: 'Squashes to −1…1 — zero-centered', creates: [act('tanh', 'Tanh')] },
  { id: 'act_softmax', label: 'Softmax', icon: '🎯', cat: 'activations', color: C.activation, kind: 'core', desc: 'Turns scores into probabilities summing to 1', creates: [act('softmax', 'Softmax')] },
  { id: 'act_hardtanh', label: 'Hard Tanh', icon: '📐', cat: 'activations', color: C.activation, kind: 'core', badge: 'NEW', desc: 'Clipped linear — cheap approximation of tanh', creates: [act('hardtanh', 'Hard Tanh')] },
  { id: 'act_prelu', label: 'PReLU', icon: '🎚️', cat: 'activations', color: C.activation, kind: 'core', badge: 'NEW', desc: 'Learnable slope for negatives', creates: [act('prelu', 'PReLU')] },

  /* ── Blocks (composites — add several layers at once) ────── */
  { id: 'blk_conv_relu', label: 'Conv + ReLU', icon: '🧱', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Filter bank then gate — the atomic unit of CNNs', creates: [conv(32), relu()] },
  { id: 'blk_conv_bn_relu', label: 'Conv + BN + ReLU', icon: '🧱', cat: 'blocks', color: C.block, kind: 'composite', desc: 'The modern default conv block', creates: [conv(32), bn(), relu()] },
  { id: 'blk_conv_bn_relu_pool', label: 'Conv + BN + ReLU + Pool', icon: '🧱', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Full downscaling stage', creates: [conv(32), bn(), relu(), pool()] },
  { id: 'blk_double_conv', label: 'Double Conv (VGG)', icon: '🏛️', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Conv→BN→ReLU ×2 — deeper features, same size', creates: [conv(32), bn(), relu(), conv(32), bn(), relu()] },
  { id: 'blk_double_conv_pool', label: 'Double Conv + Pool', icon: '🏛️', cat: 'blocks', color: C.block, kind: 'composite', desc: 'VGG block with downscaling', creates: [conv(32), bn(), relu(), conv(32), bn(), relu(), pool()] },
  { id: 'blk_triple_conv', label: 'Triple Conv', icon: '🏰', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Three conv layers — very deep features', creates: [conv(32), bn(), relu(), conv(32), bn(), relu(), conv(32), bn(), relu()] },
  { id: 'blk_vgg_a', label: 'VGG-ish · 64', icon: '🏛️', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Two 64-filter convs + pool (VGG16 style)', creates: [conv(64), bn(), relu(), conv(64), bn(), relu(), pool()] },
  { id: 'blk_vgg_b', label: 'VGG-ish · 128', icon: '🏛️', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Two 128-filter convs + pool', creates: [conv(128), bn(), relu(), conv(128), bn(), relu(), pool()] },
  { id: 'blk_vgg_c', label: 'VGG-ish · 256', icon: '🏛️', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Two 256-filter convs + pool', creates: [conv(256), bn(), relu(), conv(256), bn(), relu(), pool()] },
  { id: 'blk_bottleneck', label: 'Bottleneck 1×1→3×3→1×1', icon: '🍾', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Squeeze, think, expand — ResNet’s workhorse, sequential', creates: [L('conv2d', 'Conv 1×1', { filters: 32, kernel: 1, stride: 1, padding: 0 }), bn(), relu(), conv(32), bn(), relu(), L('conv2d', 'Conv 1×1', { filters: 64, kernel: 1, stride: 1, padding: 0 }), bn(), relu()] },
  { id: 'blk_depthwise_mobile', label: 'MobileNet Depthwise Block', icon: '📱', cat: 'blocks', color: C.block, kind: 'composite', badge: 'NEW', desc: 'Pointwise expand → depthwise → pointwise — the MobileNet block', creates: [L('conv2d', 'Pointwise 1×1', { filters: 32, kernel: 1, stride: 1, padding: 0 }), bn(), relu(), L('conv2d', 'Depthwise 3×3', { filters: 32, kernel: 3, stride: 1, padding: 1, groups: 32 }), bn(), relu(), L('conv2d', 'Pointwise 1×1', { filters: 64, kernel: 1, stride: 1, padding: 0 }), bn(), relu()] },
  { id: 'blk_resnet_seq', label: 'Residual Body (sequential)', icon: '🧬', cat: 'blocks', color: C.block, kind: 'composite', badge: 'BETA', desc: 'Conv→BN→ReLU→Conv→BN — note: skip link needs a graph builder (see suggestions)', creates: [conv(64), bn(), relu(), conv(64), bn()] },
  { id: 'blk_se_conv', label: 'Conv + BN + ReLU + SE', icon: '🎚️', cat: 'blocks', color: C.block, kind: 'composite', badge: 'NEW', desc: 'The SENet block: find features, then learn which ones matter', creates: [conv(32), bn(), relu(), se(8)] },
  { id: 'blk_gap_head', label: 'GAP Head (photo-friendly)', icon: '🌐', cat: 'blocks', color: C.block, kind: 'composite', badge: 'NEW', desc: 'Global Average Pooling → Dropout → Dense 10. Keeps a 64×64 photo model far under the parameter limit', creates: [gap(), drop(0.3), dense(10)] },
  { id: 'blk_stem', label: 'Stem Conv', icon: '🌱', cat: 'blocks', color: C.block, kind: 'composite', desc: 'First conv on raw pixels + BN + ReLU', creates: [conv(32), bn(), relu()] },
  { id: 'blk_downsample', label: 'Downsample Stage', icon: '⬇️', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Learned stride-2 halving with normalization', creates: [L('conv2d', 'Conv stride 2', { filters: 64, kernel: 3, stride: 2, padding: 1 }), bn(), relu()] },
  { id: 'blk_bn_relu', label: 'BN + ReLU', icon: '📏⚡', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Normalize then gate', creates: [bn(), relu()] },
  { id: 'blk_relu_dropout', label: 'ReLU + Dropout', icon: '⚡🎲', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Gate then regularize', creates: [relu(), drop(0.2)] },
  { id: 'blk_conv_dropout', label: 'Conv + BN + ReLU + Dropout', icon: '🧱🎲', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Conv block with built-in regularization', creates: [conv(32), bn(), relu(), drop(0.25)] },
  { id: 'blk_dense_bn', label: 'Dense + BN + ReLU', icon: '🧠📏', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Dense block that self-normalizes', creates: [dense(128), bn(), relu()] },

  /* ── Dense & heads ──────────────────────────────────────── */
  { id: 'head_classifier', label: 'Classifier Head', icon: '🎯', cat: 'dense', color: C.dense, kind: 'composite', desc: 'Flatten → Dense 128 → Dropout → Dense 10 — ready to attach', creates: [flat(), dense(128), drop(0.3), dense(10)] },
  { id: 'head_big', label: 'Big Classifier Head', icon: '🏛️', cat: 'dense', color: C.dense, kind: 'composite', desc: 'Flatten → 512 → 256 → Dropout → 10 for large images', creates: [flat(), dense(512), relu(), dense(256), relu(), drop(0.4), dense(10)] },
  { id: 'head_mlp_small', label: 'Small MLP Head', icon: '🧠', cat: 'dense', color: C.dense, kind: 'composite', desc: 'Flatten → 64 → ReLU → 10 — CPU-friendly end', creates: [flat(), dense(64), relu(), dense(10)] },
  { id: 'mlp_block', label: 'MLP Block', icon: '🔗', cat: 'dense', color: C.dense, kind: 'composite', desc: 'Dense 128 → ReLU → Dense 64 → ReLU', creates: [dense(128), relu(), dense(64), relu()] },
  { id: 'dense_256', label: 'Dense · 256', icon: '🧠', cat: 'dense', color: C.dense, kind: 'core', desc: 'Wide decision layer', creates: [dense(256)] },
  { id: 'dense_512', label: 'Dense · 512', icon: '🧠', cat: 'dense', color: C.dense, kind: 'core', desc: 'Extra-wide decision layer', creates: [dense(512)] },
  { id: 'dense_2048', label: 'Dense · 2048', icon: '🧠', cat: 'dense', color: C.dense, kind: 'core', desc: 'Overkill width — for very rich features', creates: [dense(2048)] },
  { id: 'dense_10', label: 'Dense · 10 (classes)', icon: '🔢', cat: 'dense', color: C.dense, kind: 'core', desc: 'Ten outputs — matches MNIST/CIFAR classes', creates: [dense(10)] },

  /* ── Pooling ─────────────────────────────────────────────── */
  { id: 'maxpool_3', label: 'MaxPool 3×3', icon: '🔎', cat: 'pooling', color: C.pooling, kind: 'core', desc: 'Wider window — aggressive shrink', creates: [L('maxpool', 'MaxPool', { size: 3, stride: 2 })] },
  { id: 'maxpool_4', label: 'MaxPool 4×4 · stride 4', icon: '🔎', cat: 'pooling', color: C.pooling, kind: 'core', desc: 'Quarter the size in one step', creates: [L('maxpool', 'MaxPool', { size: 4, stride: 4 })] },
  { id: 'avgpool_2', label: 'AvgPool 2×2', icon: '🕳️', cat: 'pooling', color: C.pooling, kind: 'core', desc: 'Gentle averaging shrink', creates: [L('avgpool', 'AvgPool', { size: 2, stride: 2 })] },
  { id: 'avgpool_4', label: 'AvgPool 4×4', icon: '🕳️', cat: 'pooling', color: C.pooling, kind: 'core', desc: 'Aggressive averaging shrink', creates: [L('avgpool', 'AvgPool', { size: 4, stride: 4 })] },
  { id: 'gap_pool', label: 'Global Average Pooling', icon: '🌐', cat: 'pooling', color: C.pooling, kind: 'core', badge: 'NEW', desc: 'Pool everything at once — the modern alternative to Flatten', creates: [gap()] },
  { id: 'gap_dense10', label: 'GAP → Dense (classes)', icon: '🌐', cat: 'pooling', color: C.pooling, kind: 'composite', badge: 'NEW', desc: 'Global average pooling straight into the answer layer — smallest head that still works on photos', creates: [gap(), dense(10)] },

  /* ── Regularization ─────────────────────────────────────── */
  { id: 'drop_02', label: 'Dropout · 0.2', icon: '🎲', cat: 'regularizer', color: C.regularizer, kind: 'core', desc: 'Light regularization', creates: [drop(0.2)] },
  { id: 'drop_04', label: 'Dropout · 0.4', icon: '🎲', cat: 'regularizer', color: C.regularizer, kind: 'core', desc: 'Medium regularization', creates: [drop(0.4)] },
  { id: 'drop_05', label: 'Dropout · 0.5', icon: '🎲', cat: 'regularizer', color: C.regularizer, kind: 'core', desc: 'Strong regularization — small datasets', creates: [drop(0.5)] },
  { id: 'drop2d_025', label: 'Dropout2D · 0.25', icon: '🌫️', cat: 'regularizer', color: C.regularizer, kind: 'core', desc: 'Spatial dropout for conv stacks', creates: [L('dropout2d', 'Dropout2D', { rate: 0.25 })] },

  /* ── Annotate (markers, never trained) ───────────────────── */
  { id: 'note', label: 'Sticky Note', icon: '📝', cat: 'annotate', color: C.annotate, kind: 'marker', desc: 'Pin a comment on the canvas — ignored by training', creates: [L('note', 'Note', { text: 'Write something…' })] },
  { id: 'flag_idea', label: 'Idea Flag', icon: '🚩', cat: 'annotate', color: C.annotate, kind: 'marker', desc: 'Mark a spot to revisit', creates: [L('note', 'Idea', {})] },
  { id: 'milestone', label: 'Milestone', icon: '📍', cat: 'annotate', color: C.annotate, kind: 'marker', desc: 'Checkpoint marker in a long architecture', creates: [L('note', 'Milestone', {})] },
  { id: 'pin', label: 'Pin', icon: '📌', cat: 'annotate', color: C.annotate, kind: 'marker', desc: 'Anchor an important layer', creates: [L('note', 'Pinned', {})] },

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
  { id: 'blk_resblock', label: 'Residual Block', icon: '🧬', cat: 'blocks', color: C.block, kind: 'core', badge: 'NEW', desc: 'Skip connection — two convs that learn a correction, not the whole picture', creates: [L('resblock', 'Residual Block', { filters: 32, stride: 1 })] },
  { id: 'blk_conv_unit', label: 'Conv → BatchNorm → ReLU', icon: '🧱', cat: 'blocks', color: C.block, kind: 'composite', desc: 'A common, compatible image-feature unit. Inserts three editable blocks.', creates: [conv(32), bn(), relu()] },
  { id: 'blk_double_conv', label: 'Double Conv Block', icon: '🏗️', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Two conv-normalize-activate units followed by pooling. Good for a small image CNN.', creates: [conv(32), bn(), relu(), conv(32), bn(), relu(), pool()] },
  { id: 'blk_dense_head', label: 'Small Dense Head', icon: '🧠', cat: 'blocks', color: C.block, kind: 'composite', desc: 'Flatten → Dense → ReLU → Dropout. Add after convolution features; choose output width for your task.', creates: [flat(), dense(64), relu(), drop(0.2)] },
  { id: 'soon_inception', label: 'Inception Block', icon: '🔺', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Parallel branches — needs multi-path execution' },
  { id: 'soon_unet', label: 'U-Net', icon: '🏥', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Encoder/decoder with skips — segmentation' },
  { id: 'soon_attention', label: 'Spatial Attention', icon: '👁️', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Learn where to look (per pixel). Which *feature* to trust is already real: the SE Block' },
  { id: 'soon_transformer', label: 'Transformer Block', icon: '🧩', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Self-attention layers for vision transformers' },
  { id: 'soon_lstm', label: 'LSTM', icon: '🔁', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'For sequences — text, time series' },
  { id: 'soon_gru', label: 'GRU', icon: '🔂', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Lighter recurrent unit' },
  { id: 'soon_freeze', label: 'Freeze Layers', icon: '🧊', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Transfer learning — train head only' },
  { id: 'train_augment', label: 'Enable image augmentation', icon: '🔄', cat: 'training', color: C.data, kind: 'action', action: 'enable_augmentation', badge: 'NEW', desc: 'Turn on random transforms for your custom image training split' },
  { id: 'train_lr_schedule', label: 'Use cosine LR schedule', icon: '📉', cat: 'training', color: C.data, kind: 'action', action: 'set_cosine_schedule', badge: 'NEW', desc: 'Gradually reduce the learning rate with cosine decay during training' },
  { id: 'train_gradcam', label: 'Explain a prediction (Grad-CAM)', icon: '🔥', cat: 'training', color: C.data, kind: 'action', action: 'show_gradcam', desc: 'Open the existing Grad-CAM panel to visualize image regions that influenced a CNN prediction' },
  { id: 'train_lan_group', label: 'LAN Group Training (Beta)', icon: '👥', cat: 'training', color: C.data, kind: 'action', action: 'open_lan_training', badge: 'BETA', desc: 'Open opt-in CPU DDP with consent on a trusted private network; not public-internet P2P' },
  { id: 'soon_distill', label: 'Distillation', icon: '🍶', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Compress a big model into a tiny one' },
  { id: 'soon_prune', label: 'Pruning', icon: '✂️', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Remove dead weights safely' },
  { id: 'soon_ensemble', label: 'Ensemble', icon: '🎼', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Train several, vote together' },
  { id: 'soon_hyperopt', label: 'Hyperparameter Sweep', icon: '🎛️', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'Auto search over lr / batch / architecture' },
  { id: 'soon_tflite', label: 'TFLite Export', icon: '🤖', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'For Android on-device inference' },
  { id: 'soon_coreml', label: 'CoreML Export', icon: '🍎', cat: 'soon', color: C.soon, kind: 'soon', badge: 'SOON', desc: 'For iPhone / macOS on-device inference' },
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
]
