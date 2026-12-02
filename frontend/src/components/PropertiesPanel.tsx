import { LayerNode, LAYER_META } from '../lib/types'

interface Props {
  layer: LayerNode | null
  onUpdate: (id: string, params: Record<string, number | string>) => void
  onDelete: (id: string) => void
  onMove: (id: string, dir: -1 | 1) => void
}

const ACTIVATIONS: { value: string; label: string }[] = [
  { value: 'relu', label: 'ReLU (most common)' },
  { value: 'leaky_relu', label: 'Leaky ReLU' },
  { value: 'elu', label: 'ELU' },
  { value: 'selu', label: 'SELU (self-normalizing)' },
  { value: 'gelu', label: 'GELU (Transformer)' },
  { value: 'silu', label: 'Swish / SiLU' },
  { value: 'mish', label: 'Mish' },
  { value: 'sigmoid', label: 'Sigmoid' },
  { value: 'tanh', label: 'Tanh' },
  { value: 'softmax', label: 'Softmax' },
  { value: 'hardtanh', label: 'Hard Tanh' },
  { value: 'prelu', label: 'PReLU (learnable)' },
]

export default function PropertiesPanel({ layer, onUpdate, onDelete, onMove }: Props) {
  if (!layer) {
    return (
      <div className="panel">
        <h3>⚙️ Properties</h3>
        <p className="hint">Click a block on the canvas to edit its settings here.</p>
        <div className="empty">
          <div style={{ fontSize: 32 }}>👆</div>
          <p>No block selected</p>
        </div>
      </div>
    )
  }

  const meta = LAYER_META[layer.type]
  const p = layer.params

  const set = (k: string, v: number | string) => onUpdate(layer.id, { ...p, [k]: v })
  const isMarker = layer.type === 'start' || layer.type === 'end' || layer.type === 'note'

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
          <label>Groups <span className="hint">(groups = filters → depthwise, the MobileNet trick)</span>
            <input type="number" min={1} value={Number(p.groups ?? 1)} onChange={(e) => set('groups', Number(e.target.value))} />
          </label>
        </>
      )}

      {layer.type === 'resblock' && (
        <>
          <label>Filters (block width — also what the skip path carries)
            <input type="number" value={Number(p.filters)} onChange={(e) => set('filters', Number(e.target.value))} />
          </label>
          <label>Stride
            <select value={String(p.stride ?? 1)} onChange={(e) => set('stride', Number(e.target.value))}>
              <option value="1">1 — keep spatial size</option>
              <option value="2">2 — halve it (the first block should keep size)</option>
            </select>
          </label>
          <p className="hint">Two 3×3 convs with a skip connection around them. The model learns a <em>correction</em> to its input instead of the whole picture — that's the trick that made very deep networks trainable.</p>
        </>
      )}

      {layer.type === 'seblock' && (
        <>
          <label>Reduction (how far the gate squeezes before scoring)
            <select value={String(p.reduction ?? 8)} onChange={(e) => set('reduction', Number(e.target.value))}>
              <option value="4">4 — bigger gate, more parameters, can overfit small datasets</option>
              <option value="8">8 — the standard default</option>
              <option value="16">16 — cheapest gate</option>
              <option value="32">32 — very cheap, for tiny models</option>
            </select>
          </label>
          <p className="hint">Squeeze-and-Excitation: the block averages each feature map to one number, scores it 0–1, and multiplies the map by that score. Shape in = shape out, so you can drop it anywhere between convolutions. It decides <em>which kind</em> of feature to trust, not <em>where</em> in the picture to look (that is Spatial Attention, still coming).</p>
        </>
      )}

      {layer.type === 'gap' && (
        <p className="hint">No settings — Global Average Pooling always shrinks the grid to 1×1, leaving one number per feature map. The Dense layer after it therefore needs only <strong>channels</strong> inputs instead of channels × width × height. On 64×64 photos that is the difference between millions of parameters and a few thousand, which is what keeps your model under the 5-million limit.</p>
      )}

      {layer.type === 'activation' && (
        <label>Kind
          <select value={String(p.kind)} onChange={(e) => set('kind', e.target.value)}>
            {ACTIVATIONS.map((a) => <option key={a.value} value={a.value}>{a.label}</option>)}
          </select>
        </label>
      )}

      {(layer.type === 'maxpool' || layer.type === 'avgpool') && (
        <>
          <label>{layer.type === 'maxpool' ? 'Pool' : 'Average'} size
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

      {layer.type === 'dropout2d' && (
        <label>Drop whole feature maps (0.0 – 0.9)
          <input type="number" step="0.05" min="0" max="0.9" value={Number(p.rate)} onChange={(e) => set('rate', Number(e.target.value))} />
        </label>
      )}

      {layer.type === 'dense' && (
        <label>Units (neurons)
          <input type="number" value={Number(p.units)} onChange={(e) => set('units', Number(e.target.value))} />
        </label>
      )}

      {layer.type === 'note' && (
        <label>Note text
          <input type="text" value={String(p.text ?? '')} onChange={(e) => set('text', e.target.value)} />
        </label>
      )}

      {layer.type === 'batchnorm' && (
        <p className="hint">No settings needed — this layer just works. ✅</p>
      )}

      {layer.type === 'flatten' && (
        <p className="hint">No settings — unrolls the 2D grid of features into one list. ✅</p>
      )}

      {(layer.type === 'start' || layer.type === 'end') && (
        <p className="hint">A {layer.type === 'start' ? 'green entry' : 'finish'} marker. It shows where data enters and leaves — it is not trained and appears in no calculations. ✅</p>
      )}

      {isMarker && (
        <p className="hint">Showing on the canvas only — markers are skipped during training and export.</p>
      )}
    </div>
  )
}
