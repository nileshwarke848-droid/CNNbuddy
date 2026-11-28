import { LayerNode, LAYER_META } from '../lib/types'

interface Props {
  layer: LayerNode | null
  onUpdate: (id: string, params: Record<string, number | string>) => void
  onDelete: (id: string) => void
  onMove: (id: string, dir: -1 | 1) => void
}

export default function PropertiesPanel({ layer, onUpdate, onDelete, onMove }: Props) {
  if (!layer) {
    return (
      <div className="panel">
        <h3>⚙️ Properties</h3>
        <p className="hint">Click a layer on the canvas to edit its settings here.</p>
        <div className="empty">
          <div style={{ fontSize: 32 }}>👆</div>
          <p>No layer selected</p>
        </div>
      </div>
    )
  }

  const meta = LAYER_META[layer.type]
  const p = layer.params

  const set = (k: string, v: number | string) => onUpdate(layer.id, { ...p, [k]: v })

  return (
    <div className="panel">
      <h3>
        {meta.icon} {meta.label}
      </h3>
      <p className="hint">{meta.desc}</p>

      <div className="row-btns">
        <button onClick={() => onMove(layer.id, -1)}>↑ Up</button>
        <button onClick={() => onMove(layer.id, 1)}>↓ Down</button>
        <button className="danger" onClick={() => onDelete(layer.id)}>🗑 Delete</button>
      </div>

      {layer.type === 'conv2d' && (
        <>
          <label>Filters (how many patterns to find)
            <input type="number" value={Number(p.filters)} onChange={(e) => set('filters', Number(e.target.value))} />
          </label>
          <label>Kernel size (filter size)
            <input type="number" value={Number(p.kernel)} onChange={(e) => set('kernel', Number(e.target.value))} />
          </label>
          <label>Stride
            <input type="number" value={Number(p.stride)} onChange={(e) => set('stride', Number(e.target.value))} />
          </label>
          <label>Padding
            <input type="number" value={Number(p.padding)} onChange={(e) => set('padding', Number(e.target.value))} />
          </label>
        </>
      )}

      {layer.type === 'activation' && (
        <label>Kind
          <select value={String(p.kind)} onChange={(e) => set('kind', e.target.value)}>
            <option value="relu">ReLU (most common)</option>
            <option value="sigmoid">Sigmoid</option>
            <option value="tanh">Tanh</option>
            <option value="softmax">Softmax</option>
          </select>
        </label>
      )}

      {layer.type === 'maxpool' && (
        <>
          <label>Pool size
            <input type="number" value={Number(p.size)} onChange={(e) => set('size', Number(e.target.value))} />
          </label>
          <label>Stride
            <input type="number" value={Number(p.stride)} onChange={(e) => set('stride', Number(e.target.value))} />
          </label>
        </>
      )}

      {layer.type === 'dropout' && (
        <label>Drop rate (0.0 – 0.9)
          <input type="number" step="0.1" min="0" max="0.9" value={Number(p.rate)} onChange={(e) => set('rate', Number(e.target.value))} />
        </label>
      )}

      {layer.type === 'dense' && (
        <label>Units (neurons)
          <input type="number" value={Number(p.units)} onChange={(e) => set('units', Number(e.target.value))} />
        </label>
      )}

      {(layer.type === 'batchnorm' || layer.type === 'flatten') && (
        <p className="hint">No settings needed — this layer just works. ✅</p>
      )}
    </div>
  )
}
