import { useMemo, useState } from 'react'
import { LayerNode, LAYER_META, TrainSettings, uid } from '../lib/types'
import { simulateShapes, datasetMeta } from '../lib/simulate'
import { SavedModel, cloneLayers, deleteFromRegistry, diffModels, estimateParams, formatParams, modelVerdict, renameInRegistry, saveToRegistry } from '../lib/registry'

interface Props {
  layers: LayerNode[]
  settings: TrainSettings
  selectedId: string | null
  registry: SavedModel[]
  onLayersChange: (layers: LayerNode[]) => void
  onLoadModel: (layers: LayerNode[], name: string) => void
  onEditInMaker: (id: string) => void
  onRegistryChanged: () => void
  onNotify: (msg: string) => void
}

function chipsFor(l: LayerNode): string[] {
  const p = l.params
  switch (l.type) {
    case 'resblock': return [`${p.filters} filters`, `s${p.stride ?? 1}`, 'skip']
    case 'gap': return ['global average', '→ 1×1']
    case 'seblock': return [`÷${p.reduction ?? 8}`, 'channel gate']
    case 'spatialattention': return [`${p.kernel ?? 7}×${p.kernel ?? 7} mask`, 'where to look']
    case 'bottleneck': return [`${p.filters ?? 16} → ${(Number(p.filters ?? 16)) * 4}`, `s${p.stride ?? 1}`, 'skip']
    case 'invertedresidual': return [`${p.filters ?? 32} out`, `×${p.expand ?? 4} wide`, `s${p.stride ?? 1}`]
    case 'pad': return [`+${p.size ?? 1} border`, String(p.kind ?? 'zero') === 'reflect' ? 'mirrored' : 'zeros']
    case 'upsample': return [`×${p.scale ?? 2}`, String(p.mode ?? 'bilinear')]
    case 'convtranspose': return [`${p.filters ?? 32} filters`, `${p.kernel ?? 4}×${p.kernel ?? 4}`, `grow ×${p.stride ?? 2}`]
    case 'pixelshuffle': return [`×${p.scale ?? 2} bigger`, 'channels → pixels']
    case 'globalmaxpool': return ['strongest value', '→ 1×1']
    case 'adaptivepool': return [`→ ${p.size ?? 4}×${p.size ?? 4}`, String(p.kind ?? 'avg') === 'max' ? 'strongest' : 'average']
    case 'groupnorm': return [`${p.groups ?? 4} groups`]
    case 'alphadropout': return [`drop ${p.rate ?? 0.2}`, 'pairs with SELU']
    case 'gaussnoise': return [`fuzz ${p.std ?? 0.05}`, 'training only']
    case 'conv2d': return [`${p.filters} filters`, `${p.kernel}×${p.kernel}`, `s${p.stride}`, `pad ${p.padding}`, Number(p.groups ?? 1) > 1 ? `groups ${p.groups}` : ''].filter(Boolean)
    case 'activation': return [String(p.kind).replace('_', ' ').toUpperCase()]
    case 'maxpool': case 'avgpool': return [`${p.size}×${p.size}`, `stride ${p.stride}`]
    case 'batchnorm': return ['normalize']
    case 'dropout': return [`drop ${p.rate}`]
    case 'dropout2d': return [`drop 2d ${p.rate}`]
    case 'flatten': return ['grid → list']
    case 'dense': return [`${p.units} units`]
    case 'note': return [String(p.text ?? 'note').slice(0, 28)]
    case 'start': return ['entry']
    case 'end': return ['exit']
    default: return []
  }
}

export default function LayersEditor(props: Props) {
  const { layers, settings, registry } = props
  const [saveName, setSaveName] = useState('')
  const [renamingId, setRenamingId] = useState<string | null>(null)
  const [renameValue, setRenameValue] = useState('')
  const [compareId, setCompareId] = useState<string | null>(null)

  /** Newest saved version of the same name, or undefined — powers the compare view. */
  const prevVersion = (m: SavedModel): SavedModel | undefined => {
    const v = m.version ?? 1
    return registry
      .filter((o) => o.name === m.name && o.id !== m.id && (o.version ?? 1) < v)
      .sort((a, b) => (b.version ?? 1) - (a.version ?? 1))[0]
  }

  const steps = useMemo(() => simulateShapes(layers, datasetMeta(settings.dataset)), [layers, settings.dataset])
  const verdict = useMemo(() => modelVerdict(layers), [layers])
  const est = useMemo(() => estimateParams(layers, settings.dataset), [layers, settings.dataset])

  const move = (index: number, dir: -1 | 1) => {
    const swap = index + dir
    if (swap < 0 || swap >= layers.length) return
    const copy = [...layers]
    ;[copy[index], copy[swap]] = [copy[swap], copy[index]]
    props.onLayersChange(copy)
  }
  const remove = (id: string) => props.onLayersChange(layers.filter((l) => l.id !== id))
  const duplicate = (index: number) => {
    const copy = [...layers]
    copy.splice(index + 1, 0, { ...layers[index], id: uid(), params: { ...layers[index].params } })
    props.onLayersChange(copy)
  }

  const saveCurrent = () => {
    const name = saveName.trim() || 'My CNN'
    saveToRegistry(name, layers.filter((l) => l.type !== 'start' && l.type !== 'end' && l.type !== 'note'), settings.dataset)
    setSaveName('')
    props.onRegistryChanged()
    props.onNotify(`Saved “${name}” to My Models`)
  }

  const exportRegistryItem = (m: SavedModel) => {
    const blob = new Blob([JSON.stringify({ name: m.name, layers: m.layers, settings: { dataset: m.dataset } }, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${m.name.replace(/\s+/g, '_')}.cnnbuddy.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="view-scroll">
      <div className="layers-editor">
        {/* ── This model ─────────────────────────────── */}
        <div className="view-hero compact">
          <span className="view-hero-kicker">Layers Editor</span>
          <h1>Every layer, in order. <em>Tweak without opening the terminal.</em></h1>
          <p>Reorder, duplicate and retune the blocks of your current model. Changes apply instantly to the Maker canvas.</p>
        </div>

        <div className="le-toolbar panel">
          <div className="le-stats">
            <span><strong>{layers.filter((l) => !['start', 'end', 'note'].includes(l.type)).length}</strong> layers</span>
            <span><strong>≈{formatParams(est)}</strong> params</span>
            <span className={verdict.ok ? 'le-ok' : 'le-warn'}>{verdict.ok ? '✔ Ready to train' : `⚠ ${verdict.issues.length} thing${verdict.issues.length > 1 ? 's' : ''} to look at`}</span>
          </div>
          <div className="le-save">
            <input
              type="text"
              className="le-save-input"
              placeholder="Name this model…"
              value={saveName}
              onChange={(e) => setSaveName(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && saveCurrent()}
              aria-label="Name this model"
            />
            <button className="le-save-btn" onClick={saveCurrent} disabled={layers.length === 0}>💾 Save to My Models</button>
          </div>
        </div>

        {!verdict.ok && verdict.issues.length > 0 && (
          <ul className="le-issues">{verdict.issues.map((i) => <li key={i}>{i}</li>)}</ul>
        )}

        <div className="le-table panel">
          {layers.length === 0 && (
            <div className="empty" style={{ padding: '34px 12px' }}>
              <div style={{ fontSize: 30 }}>🧱</div>
              <p>The canvas is blank.</p>
              <button className="le-save-btn" onClick={() => props.onEditInMaker('')}>Open the CNN Maker to add blocks →</button>
            </div>
          )}
          {layers.map((l, i) => {
            const meta = LAYER_META[l.type]
            const isMarker = l.type === 'start' || l.type === 'end' || l.type === 'note'
            return (
              <div key={l.id} className={`le-row ${props.selectedId === l.id ? 'active' : ''} ${isMarker ? 'marker' : ''}`}>
                <span className="le-idx">{i + 1}</span>
                <span className="le-icon" style={{ background: `${meta.color}1A`, color: meta.color }}>{meta.icon}</span>
                <span className="le-name">
                  <strong>{l.label}</strong>
                  <span className="le-chips">{chipsFor(l).map((c) => <em key={c}>{c}</em>)}</span>
                </span>
                <span className="le-shape">{steps[i]?.inShape} <span className="le-arrow">→</span> {steps[i]?.outShape}</span>
                <span className="le-actions">
                  <button title="Move up" onClick={() => move(i, -1)} disabled={i === 0}>↑</button>
                  <button title="Move down" onClick={() => move(i, 1)} disabled={i === layers.length - 1}>↓</button>
                  <button title="Duplicate" onClick={() => duplicate(i)}>⧉</button>
                  <button title="Edit in Maker" onClick={() => props.onEditInMaker(l.id)}>✎</button>
                  <button title="Delete" className="danger" onClick={() => remove(l.id)}>🗑</button>
                </span>
              </div>
            )
          })}
        </div>

        {/* ── My saved models ────────────────────────── */}
        <div className="view-hero compact" style={{ marginTop: 8 }}>
          <span className="view-hero-kicker">My Models</span>
          <h2 className="le-subhead">Saved architectures <em>— load, rename, export, delete</em></h2>
        </div>

        {registry.length === 0 ? (
          <div className="home-empty"><div style={{ fontSize: 26 }}>📦</div><p>Nothing saved yet. Build a model above, then hit <strong>💾 Save to My Models</strong>.</p></div>
        ) : (
          <div className="le-registry">
            {registry.map((m) => (
              <div key={m.id} className="le-saved">
                <div className="le-saved-head">
                  <span className="le-saved-icon">{m.icon}</span>
                  {renamingId === m.id ? (
                    <input
                      autoFocus
                      className="le-save-input"
                      value={renameValue}
                      onChange={(e) => setRenameValue(e.target.value)}
                      onBlur={() => { renameInRegistry(m.id, renameValue); setRenamingId(null); props.onRegistryChanged() }}
                      onKeyDown={(e) => { if (e.key === 'Enter') { renameInRegistry(m.id, renameValue); setRenamingId(null); props.onRegistryChanged() } }}
                    />
                  ) : (
                    <button className="le-saved-name" title="Rename" onClick={() => { setRenamingId(m.id); setRenameValue(m.name) }}>{m.name} ✎</button>
                  )}
                  {(m.version ?? 1) > 1 && <span className="le-version" title="Version (saves of the same name auto-increment)">v{m.version}</span>}
                </div>
                <div className="le-saved-meta">{m.layers.length} layers · ≈{formatParams(estimateParams(m.layers, m.dataset))} params · saved {new Date(m.createdAt).toLocaleDateString()}</div>
                {prevVersion(m) && (
                  <button className="le-compare-toggle" onClick={() => setCompareId(compareId === m.id ? null : m.id)}>
                    {compareId === m.id ? 'Hide changes' : `⇄ What changed vs v${prevVersion(m)!.version ?? 1}?`}
                  </button>
                )}
                {compareId === m.id && prevVersion(m) && (() => {
                  const prev = prevVersion(m)!
                  const { rows, changed } = diffModels(prev.layers, m.layers)
                  return (
                    <div className="le-diff" aria-label={`Diff of v${prev.version ?? 1} and v${m.version ?? 1}`}>
                      <div className="le-diff-head">v{prev.version ?? 1} → v{m.version ?? 1} · {changed} change{changed === 1 ? '' : 's'}</div>
                      {rows.map((r) => (
                        <div key={r.index} className={`le-diff-row ${r.kind}`}>
                          <span className="le-diff-icon">{r.kind === 'same' ? '=' : r.kind === 'changed' ? '~' : r.kind === 'added' ? '+' : '−'}</span>
                          <span className="le-diff-label">{r.label}{r.detail && <small>{r.detail}</small>}</span>
                        </div>
                      ))}
                    </div>
                  )
                })()}
                <div className="le-saved-actions">
                  <button className="le-save-btn small" onClick={() => props.onLoadModel(cloneLayers(m.layers), m.name)}>Load into Maker</button>
                  <button onClick={() => exportRegistryItem(m)} title="Export .cnnbuddy.json">⬇</button>
                  <button className="danger" onClick={() => { deleteFromRegistry(m.id); props.onRegistryChanged(); props.onNotify('Deleted from My Models') }} title="Delete">🗑</button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
