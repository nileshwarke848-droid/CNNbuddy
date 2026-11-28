import { LAYER_META, LayerType } from '../lib/types'

interface Props {
  onAdd: (type: LayerType) => void
}

export default function LayerPalette({ onAdd }: Props) {
  const types = Object.keys(LAYER_META) as LayerType[]
  return (
    <div className="panel">
      <h3>🧱 Layers</h3>
      <p className="hint">Click to add to your model. Use ↑ ↓ in Properties to reorder.</p>
      <div className="palette">
        {types.map((t) => {
          const m = LAYER_META[t]
          return (
            <button
              key={t}
              className="palette-btn"
              style={{ borderLeftColor: m.color }}
              onClick={() => onAdd(t)}
              title={m.desc}
            >
              <span className="palette-icon">{m.icon}</span>
              <span>{m.label}</span>
              <span className="palette-dot" style={{ background: m.color }} aria-hidden="true" />
            </button>
          )
        })}
      </div>
      <div className="tip">
        <strong>Tip:</strong> A good starter CNN is:
        Conv → ReLU → Pool → Conv → ReLU → Pool → Flatten → Dense → Dropout → Dense
      </div>
    </div>
  )
}
