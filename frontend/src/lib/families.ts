// Scratch-style families.
//
// Scratch teaches by colour: every block in the Motion drawer is blue, every
// Looks block is purple, so a learner can see the shape of a script at a glance.
// CNNbuddy does the same for network blocks — one colour per job, and that colour
// is used everywhere the block appears: the toolbox chip, the canvas node, the
// properties panel and the layer list. Nothing here computes; it is one list of
// names, colours and plain-English blurbs, imported by the UI.

export type FamilyId = 'see' | 'gate' | 'size' | 'focus' | 'steady' | 'holdback' | 'decide' | 'canvas'

export interface Family {
  id: FamilyId
  /** Short name shown on the drawer header. */
  label: string
  icon: string
  color: string
  /** One plain sentence: what this family of blocks is for. */
  blurb: string
}

export const FAMILIES: Family[] = [
  { id: 'see',      label: 'Looking',        icon: '🔍', color: '#4C97FF',
    blurb: 'Blocks that look at the picture and learn patterns in it — edges first, then shapes, then whole objects.' },
  { id: 'gate',     label: 'Gates',          icon: '⚡', color: '#9966FF',
    blurb: 'Blocks that squash a number. They decide how much of a signal passes on, and they are what makes a deep network learnable.' },
  { id: 'size',     label: 'Shape & size',   icon: '📐', color: '#FF8C1A',
    blurb: 'Blocks that shrink, grow, pad or rearrange the picture. They learn little or nothing — they change the shape.' },
  { id: 'focus',    label: 'Attention',      icon: '🎯', color: '#FF6680',
    blurb: 'Blocks that work out where to look and which parts matter, then turn those parts up.' },
  { id: 'steady',   label: 'Steady training',icon: '🧹', color: '#59C059',
    blurb: 'Blocks that rescale numbers as they pass, so training stays calm and finishes sooner.' },
  { id: 'holdback', label: 'Hold-back',      icon: '🎲', color: '#FFBF00',
    blurb: 'Blocks that deliberately make training harder — a little noise or a few switched-off neurons — so the model learns patterns instead of memorising.' },
  { id: 'decide',   label: 'Deciding',       icon: '🧠', color: '#E64D4D',
    blurb: 'Blocks that turn what was seen into an actual answer: one score per label, or one number.' },
  { id: 'canvas',   label: 'Canvas',         icon: '🟢', color: '#8F887C',
    blurb: 'Markers and notes. They show where data enters and leaves, and they take no part in any calculation.' },
]

/** Which family a block belongs to. Keyed by the layer type CNNbuddy stores. */
export const FAMILY_OF: Record<string, FamilyId> = {
  // Looking
  conv2d: 'see', pad: 'see', resblock: 'see', bottleneck: 'see', invertedresidual: 'see',
  // Gates
  activation: 'gate',
  // Shape & size
  maxpool: 'size', avgpool: 'size', gap: 'size', globalmaxpool: 'size', adaptivepool: 'size',
  upsample: 'size', convtranspose: 'size', pixelshuffle: 'size', flatten: 'size',
  // Attention
  seblock: 'focus', spatialattention: 'focus',
  // Steady training
  batchnorm: 'steady', groupnorm: 'steady',
  // Hold-back
  dropout: 'holdback', dropout2d: 'holdback', alphadropout: 'holdback', gaussnoise: 'holdback',
  // Deciding
  dense: 'decide',
  // Canvas
  start: 'canvas', end: 'canvas', note: 'canvas',
}

export function familyOf(type: string): FamilyId {
  return FAMILY_OF[type] ?? 'canvas'
}

export function familyFor(type: string): Family {
  const id = familyOf(type)
  return FAMILIES.find((f) => f.id === id) ?? FAMILIES[FAMILIES.length - 1]
}

export function familyColor(type: string): string {
  return familyFor(type).color
}

export function familyLabel(type: string): string {
  return familyFor(type).label
}
