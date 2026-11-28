import { useEffect, useMemo, useState } from 'react'
import { LayerNode, LAYER_META, TrainSettings, uid } from '../lib/types'
import { PRESET_MODELS, PresetModel, ToolLayerSpec } from '../lib/tools'
import { SavedModel, cloneLayers, estimateParams, formatParams, modelVerdict } from '../lib/registry'

interface PresetResult { id: string; valAccuracy?: number; params?: number; dataset?: string }
interface PresetResults { results: PresetResult[]; note?: string }

interface StackGroup {
  groupId: string
  name: string
  icon: string
  layers: LayerNode[]
}

interface Props {
  settings: TrainSettings
  registry: SavedModel[]
  onBuild: (layers: LayerNode[], name: string) => void
  onSaveToRegistry: (name: string, layers: LayerNode[]) => void
  onRegistryChanged: () => void
  onNotify: (msg: string) => void
}

const specToLayer = (s: ToolLayerSpec): LayerNode => ({ id: uid(), type: s.type, label: s.label, params: { ...s.params } })

export default function CombinerView({ settings, registry, onBuild, onSaveToRegistry, onRegistryChanged, onNotify }: Props) {
  const [stack, setStack] = useState<StackGroup[]>([])
  const [name, setName] = useState('My Combined Model')
  const [presets, setPresets] = useState<PresetResults | null>(null)

  useEffect(() => {
    let alive = true
    fetch('/api/presets/results')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => { if (alive && d) setPresets(d) })
      .catch(() => { /* backend offline — badges just don't show */ })
    return () => { alive = false }
  }, [])

  const presetById = useMemo(() => new Map((presets?.results ?? []).map((r) => [r.id, r])), [presets])

  const flattened = useMemo(() => stack.flatMap((g) => g.layers), [stack])
  const est = useMemo(() => estimateParams(flattened, settings.dataset), [flattened, settings.dataset])
  const verdict = useMemo(() => modelVerdict(flattened), [flattened])

  const addGroup = (name: string, icon: string, layers: LayerNode[]) => {
    setStack((s) => [...s, { groupId: uid(), name, icon, layers }])
    onNotify(`Added “${name}” to the stack`)
  }
  const addPreset = (p: PresetModel) => addGroup(p.name, p.icon, p.layers.map(specToLayer))
  const addSaved = (m: SavedModel) => addGroup(m.name, m.icon, cloneLayers(m.layers.filter((l) => !['start', 'end', 'note'].includes(l.type))))

  const move = (i: number, dir: -1 | 1) =>
    setStack((s) => {
      const swap = i + dir
      if (swap < 0 || swap >= s.length) return s
      const copy = [...s]
      ;[copy[i], copy[swap]] = [copy[swap], copy[i]]
      return copy
    })
  const remove = (i: number) => setStack((s) => s.filter((_, idx) => idx !== i))

  const saveStack = () => {
    if (flattened.length === 0) return
    onSaveToRegistry(name.trim() || 'My Combined Model', flattened)
    onRegistryChanged()
    onNotify(`Saved “${name.trim() || 'My Combined Model'}” to My Models`)
  }
  const build = () => {
    if (flattened.length === 0) return
    onBuild(cloneLayers(flattened), name.trim() || 'My Combined Model')
  }

  return (
    <div className="view-scroll">
      <div className="combiner">
        <div className="view-hero compact">
          <span className="view-hero-kicker">The Combiner</span>
          <h1>Snap pre-made models together — <em>get a new network.</em></h1>
          <p>Pick from the library on the left. Every model lands in the stack as one block you can move, mix or drop. When the recipe looks right, send it to the Maker and train it.</p>
        </div>

        <div className="combiner-layout">
          {/* ── Library ── */}
          <div className="combiner-library">
            <div className="combiner-section-label">Pre-made architectures</div>
            {PRESET_MODELS.map((p) => {
              const layers = p.layers.map(specToLayer)
              return (
                <button key={p.id} className="combiner-card" onClick={() => addPreset(p)}>
                  <span className="combiner-card-icon">{p.icon}</span>
                  <span className="combiner-card-body">
                    <span className="combiner-card-name">{p.name}<span className="combiner-add">＋ Add</span></span>
                    <span className="combiner-card-tag">{p.tagline}</span>
                    <span className="combiner-card-meta">{p.layers.length} layers · ≈{formatParams(estimateParams(layers, settings.dataset))} params</span>
                    {presetById.has(p.id) && (
                      <span
                        className="combiner-measured"
                        title={`1-epoch smoke check on ${presetById.get(p.id)?.dataset ?? 'a toy dataset'} — a sanity signal that it builds & trains, not a scoreboard. Real accuracy depends on YOUR data.`}
                      >
                        ✓ trains · smoke-tested{typeof presetById.get(p.id)?.valAccuracy === 'number' ? ` · val ${(100 * (presetById.get(p.id)!.valAccuracy as number)).toFixed(0)}%` : ''}
                      </span>
                    )}
                  </span>
                </button>
              )
            })}
            {presets?.results?.length ? (
              <p className="hint" style={{ margin: '2px 4px 0' }}>
                ✓ = passed a 1-epoch smoke run on a tiny toy dataset (not a leaderboard — your data will differ).
                {presets.note ? ` ${presets.note}` : ''}
              </p>
            ) : null}

            <div className="combiner-section-label" style={{ marginTop: 14 }}>Your saved models {registry.length > 0 && `(${registry.length})`}</div>
            {registry.length === 0 ? (
              <p className="hint" style={{ padding: '4px 6px' }}>Nothing saved yet — save models from the Layers Editor and they will show up here, ready to combine.</p>
            ) : (
              registry.map((m) => (
                <button key={m.id} className="combiner-card" onClick={() => addSaved(m)}>
                  <span className="combiner-card-icon">{m.icon}</span>
                  <span className="combiner-card-body">
                    <span className="combiner-card-name">{m.name}<span className="combiner-add">＋ Add</span></span>
                    <span className="combiner-card-meta">{m.layers.length} layers · saved {new Date(m.createdAt).toLocaleDateString()}</span>
                  </span>
                </button>
              ))
            )}
          </div>

          {/* ── The stack ── */}
          <div className="combiner-stack panel">
            <div className="combiner-stack-head">
              <h3>🧬 The combined model</h3>
              {stack.length > 0 && <button className="reset-link" onClick={() => setStack([])}>Clear stack</button>}
            </div>

            {stack.length === 0 ? (
              <div className="empty" style={{ padding: '40px 16px' }}>
                <div style={{ fontSize: 34 }}>🧬</div>
                <p><strong>Empty stack — add your first block from the library.</strong></p>
                <p className="hint">Example: “Starter CNN” on top, “Double Conv stack” in the middle, “Big Classifier Head” at the end.</p>
              </div>
            ) : (
              <>
                <div className="combiner-groups">
                  {stack.map((g, i) => (
                    <div key={g.groupId} className="combiner-group">
                      <span className="combiner-group-idx">{i + 1}</span>
                      <span className="combiner-group-icon">{g.icon}</span>
                      <span className="combiner-group-body">
                        <strong>{g.name}</strong>
                        <span className="combiner-group-meta">{g.layers.length} layers · ≈{formatParams(estimateParams(g.layers, settings.dataset))} params</span>
                      </span>
                      <span className="combiner-group-actions">
                        <button title="Move up" onClick={() => move(i, -1)} disabled={i === 0}>↑</button>
                        <button title="Move down" onClick={() => move(i, 1)} disabled={i === stack.length - 1}>↓</button>
                        <button title="Remove from stack" onClick={() => remove(i)} className="danger">🗑</button>
                      </span>
                    </div>
                  ))}
                </div>

                {/* Flattened chain preview */}
                <div className="combiner-chain" aria-label="Flattened layer chain">
                  {flattened.map((l) => (
                    <span key={l.id} className="combiner-chip" title={l.label} style={{ borderColor: `${LAYER_META[l.type].color}55`, color: LAYER_META[l.type].color }}>
                      {LAYER_META[l.type].icon} {l.label}
                    </span>
                  ))}
                </div>

                {/* Summary + readiness */}
                <div className="combiner-summary">
                  <div className="combiner-stat"><strong>{flattened.length}</strong><span>layers</span></div>
                  <div className="combiner-stat"><strong>≈{formatParams(est)}</strong><span>params</span></div>
                  <div className="combiner-stat"><strong>{new Set(stack.map((g) => g.name)).size}</strong><span>blocks</span></div>
                </div>
                {verdict.issues.length > 0 && (
                  <ul className="le-issues">{verdict.issues.map((i) => <li key={i}>{i}</li>)}</ul>
                )}
                {verdict.ok && <p className="le-ok" style={{ marginTop: 6 }}>✔ Trainability checklist passed for dataset “{settings.dataset}”.</p>}

                {/* Actions */}
                <div className="combiner-actions">
                  <input
                    className="le-save-input"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    aria-label="Name the combined model"
                  />
                  <button onClick={saveStack}>💾 Save to My Models</button>
                  <button className="home-cta primary" onClick={build}>Send to CNN Maker & train →</button>
                </div>
                <p className="hint" style={{ marginTop: 6 }}>Sending replaces the current Maker canvas (it stays in autosave / .cnnbuddy.json, so nothing is lost).</p>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
