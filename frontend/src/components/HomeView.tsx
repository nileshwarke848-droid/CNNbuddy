import { LayerNode, TrainSettings } from '../lib/types'
import { PRESET_MODELS, PresetModel } from '../lib/tools'
import { SavedModel, estimateParams, formatParams, modelVerdict } from '../lib/registry'

interface Props {
  projectName: string
  layers: LayerNode[]
  settings: TrainSettings
  registry: SavedModel[]
  trained: boolean | null
  onNewModel: () => void
  onOpenMaker: () => void
  onOpenCombiner: () => void
  onOpenLayersEditor: () => void
  onOpenGameLab: () => void
  onOpenAgent: () => void
  onLoadPreset: (preset: PresetModel) => void
  onLoadSaved: (model: SavedModel) => void
}

export default function HomeView(props: Props) {
  const { projectName, layers, settings, registry, trained } = props
  const real = layers.filter((l) => l.type !== 'start' && l.type !== 'end' && l.type !== 'note')
  const est = estimateParams(layers, settings.dataset)
  const verdict = modelVerdict(layers)

  return (
    <div className="view-scroll">
      <div className="home">
        {/* Hero */}
        <div className="home-hero">
          <div className="home-hero-text">
            <span className="home-kicker">Welcome to your studio</span>
            <h1>Build a brain for your computer — <em>one block at a time.</em></h1>
            <p>
              Pick blocks from the toolbox — convolutions that find edges, pooling that summarizes, dense layers
              that decide. CNNbuddy wires them, trains them on your PC, and shows you every weight. No code required.
            </p>
            <div className="home-hero-ctas">
              <button className="home-cta primary" onClick={props.onNewModel}>✨ Start a new CNN</button>
              <button className="home-cta" onClick={props.onOpenCombiner}>🧬 Open the Combiner</button>
            </div>
          </div>
          <div className="home-hero-art" aria-hidden="true">
            <div className="home-hero-node start">🟢 Input</div>
            <div className="home-hero-arrow">↓</div>
            <div className="home-hero-node conv">🔍 Conv2D <small>finds edges</small></div>
            <div className="home-hero-arrow">↓</div>
            <div className="home-hero-node pool">🔎 MaxPool <small>shrinks</small></div>
            <div className="home-hero-arrow">↓</div>
            <div className="home-hero-node dense">🧠 Dense <small>decides</small></div>
          </div>
        </div>

        {/* Current canvas snapshot */}
        <div className="home-section-label">Your workbench</div>
        <div className="home-grid">
          <button className="home-card current" onClick={props.onOpenMaker}>
            <div className="home-card-top">
              <span className="home-card-icon">🎨</span>
              <span className="home-card-badge">{trained ? 'trained' : real.length ? 'in progress' : 'blank canvas'}</span>
            </div>
            <h3>{projectName || 'Untitled model'}</h3>
            <p className="home-card-sub">
              {real.length === 0
                ? 'Your canvas is empty. Click to start placing blocks.'
                : `${real.length} block${real.length === 1 ? '' : 's'} · ≈${formatParams(est)} params · dataset: ${settings.dataset}`}
            </p>
            {real.length > 0 && (
              <p className={`home-verdict ${verdict.ok ? 'ok' : 'warn'}`}>{verdict.ok ? '✔ Passes the trainability checklist' : `⚠ ${verdict.issues[0]}`}</p>
            )}
            <span className="home-card-link">Open CNN Maker →</span>
          </button>

          <button className="home-card" onClick={props.onOpenCombiner}>
            <div className="home-card-top"><span className="home-card-icon">🧬</span><span className="home-card-badge new">NEW</span></div>
            <h3>The Combiner</h3>
            <p className="home-card-sub">Stack a pre-made model, your saved models and blocks into one custom network.</p>
            <span className="home-card-link">Combine →</span>
          </button>

          <button className="home-card" onClick={props.onOpenLayersEditor}>
            <div className="home-card-top"><span className="home-card-icon">🧱</span><span className="home-card-badge new">NEW</span></div>
            <h3>Layers Editor</h3>
            <p className="home-card-sub">Reorder, duplicate, retune and save your layers and models.</p>
            <span className="home-card-link">Edit →</span>
          </button>

          <button className="home-card" onClick={props.onOpenAgent}>
            <div className="home-card-top"><span className="home-card-icon">🤖</span><span className="home-card-badge new">NEW</span></div>
            <h3>My Agent</h3>
            <p className="home-card-sub">Design your own AI assistant in plain English — chat here, or download it and run it anywhere.</p>
            <span className="home-card-link">Build yours →</span>
          </button>

          <button className="home-card" onClick={props.onOpenGameLab}>
            <div className="home-card-top"><span className="home-card-icon">🎮</span><span className="home-card-badge">RL</span></div>
            <h3>Game Lab</h3>
            <p className="home-card-sub">Watch a CNN teach itself to catch stars — reinforcement learning, live.</p>
            <span className="home-card-link">Play →</span>
          </button>
        </div>

        {/* Presets */}
        <div className="home-section-label">Pre-made architectures <span className="home-section-note">one click to load into the Maker</span></div>
        <div className="home-presets">
          {PRESET_MODELS.slice(0, 6).map((preset) => (
            <button key={preset.id} className="home-preset" onClick={() => props.onLoadPreset(preset)} title={preset.tagline}>
              <span className="home-preset-icon">{preset.icon}</span>
              <span className="home-preset-name">{preset.name}</span>
              <span className="home-preset-meta">{preset.layers.length} layers · ≈{formatParams(estimateParams(preset.layers.map((l, i) => ({ id: String(i), type: l.type, label: l.label, params: { ...l.params } })), settings.dataset))}</span>
            </button>
          ))}
        </div>

        {/* Saved models */}
        <div className="home-section-label">Your saved models <span className="home-section-note">{registry.length} saved</span></div>
        {registry.length === 0 ? (
          <div className="home-empty">
            <div style={{ fontSize: 28 }}>📦</div>
            <p><strong>Nothing saved yet.</strong> Build something in the Maker, then hit “Save to My Models” in the Layers Editor — it will live here.</p>
            <button className="home-cta" onClick={props.onOpenMaker}>Open CNN Maker →</button>
          </div>
        ) : (
          <div className="home-presets">
            {registry.slice(0, 6).map((m) => (
              <button key={m.id} className="home-preset saved" onClick={() => props.onLoadSaved(m)} title={m.note || m.name}>
                <span className="home-preset-icon">{m.icon}</span>
                <span className="home-preset-name">{m.name}</span>
                <span className="home-preset-meta">{m.layers.length} layers · {new Date(m.createdAt).toLocaleDateString()}</span>
              </button>
            ))}
          </div>
        )}

        {/* How it works */}
        <div className="home-section-label">How it works</div>
        <div className="home-steps">
          {[
            ['1', 'Pick blocks', 'Drag or click from 100+ toolbox entries — convs, pooling, blocks, heads, markers.'],
            ['2', 'See the flow', 'Every block shows the exact image shape entering and leaving it. No guessing.'],
            ['3', 'Train & keep', 'Train locally, watch the loss fall, download the model as PyTorch or Keras.'],
          ].map(([n, t, d]) => (
            <div key={n as string} className="home-step">
              <div className="home-step-n">{n}</div>
              <div><strong>{t}</strong><p>{d}</p></div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
