import { LayerNode, LAYER_META } from '../lib/types'
import { familyFor } from '../lib/families'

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
  const fam = familyFor(layer.type)
  const p = layer.params

  const set = (k: string, v: number | string) => onUpdate(layer.id, { ...p, [k]: v })
  const isMarker = layer.type === 'start' || layer.type === 'end' || layer.type === 'note'

  return (
    <div className="panel">
      <h3>
        {meta.icon} {meta.label}
      </h3>
      <p className="prop-family" style={{ borderColor: fam.color, color: fam.color }} title={fam.blurb}>
        {fam.icon} {fam.label} family
      </p>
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
          <p className="hint">Squeeze-and-Excitation: the block averages each feature map to one number, scores it 0–1, and multiplies the map by that score. Shape in = shape out, so you can drop it anywhere between convolutions. It decides <em>which kind</em> of feature to trust. For <em>where</em> in the picture to look, add the Spatial Attention block — the two together are what researchers call CBAM.</p>
        </>
      )}


      {layer.type === 'bottleneck' && (
        <>
          <label>Filters (the squeezed width — the block outputs four times this)
            <input type="number" min="1" max="256" value={Number(p.filters ?? 16)} onChange={(e) => set('filters', Number(e.target.value))} />
          </label>
          <label>Stride
            <select value={String(p.stride ?? 1)} onChange={(e) => set('stride', Number(e.target.value))}>
              <option value="1">1 — keep the picture the same size</option>
              <option value="2">2 — halve the picture</option>
            </select>
          </label>
          <p className="hint">Three convolutions with a skip connection around them: a 1×1 squeezes the channels, a 3×3 does the looking, a 1×1 expands back to four times the filters you set. The input is added to the output, so the block only has to learn the <em>difference</em>. That is how ResNet gets very deep without losing the plot.</p>
        </>
      )}

      {layer.type === 'invertedresidual' && (
        <>
          <label>Filters (the width coming out)
            <input type="number" min="1" max="512" value={Number(p.filters ?? 32)} onChange={(e) => set('filters', Number(e.target.value))} />
          </label>
          <label>Expand (how far to widen in the middle)
            <select value={String(p.expand ?? 4)} onChange={(e) => set('expand', Number(e.target.value))}>
              <option value="1">1 — no widening, cheapest</option>
              <option value="2">2 — gentle</option>
              <option value="4">4 — the MobileNetV2 default</option>
              <option value="6">6 — widest, most parameters</option>
            </select>
          </label>
          <label>Stride
            <select value={String(p.stride ?? 1)} onChange={(e) => set('stride', Number(e.target.value))}>
              <option value="1">1 — keep the picture the same size</option>
              <option value="2">2 — halve the picture</option>
            </select>
          </label>
          <p className="hint">The MobileNetV2 block, and it is the opposite of a bottleneck: widen first, then look at <em>each channel on its own</em> with a depthwise 3×3, then squeeze back down with a 1×1. The skip is kept only when nothing changes shape or width. Very few parameters for how much it sees — that is why phones use it.</p>
        </>
      )}

      {layer.type === 'spatialattention' && (
        <>
        <label>Mask window (odd number)
          <select value={String(p.kernel ?? 7)} onChange={(e) => set('kernel', Number(e.target.value))}>
            <option value="3">3×3 — fine, looks at close neighbours</option>
            <option value="5">5×5 — a little wider</option>
            <option value="7">7×7 — the usual choice</option>
            <option value="9">9×9 — wide, for big pictures</option>
          </select>
        </label>
        <p className="hint">Where to look. The block takes the average and the strongest value across all feature maps at each spot, learns one 0–1 mask from them, and multiplies the picture by that mask — so important places stand out and blank background fades. Shape in = shape out. The SE Block decides <em>which feature</em> to trust; this one decides <em>which spot</em>.</p>
        </>
      )}

      {layer.type === 'pad' && (
        <>
          <label>Border width (pixels on each side)
            <input type="number" min="1" max="32" value={Number(p.size ?? 1)} onChange={(e) => set('size', Number(e.target.value))} />
          </label>
          <label>Border made of
            <select value={String(p.kind ?? 'zero')} onChange={(e) => set('kind', e.target.value)}>
              <option value="zero">Zeros — plain black border</option>
              <option value="reflect">Mirrored edge — copies the picture's own edge pixels</option>
            </select>
          </label>
          <p className="hint">Padding grows the picture by the border on every side. A 3×3 Conv normally shrinks the picture by 2; with a 1-pixel border it comes back the same size. Mirrored edges often suit photos better than black, because black is a value the Conv has to learn to ignore.</p>
        </>
      )}

      {layer.type === 'upsample' && (
        <>
          <label>Scale (how much bigger)
            <select value={String(p.scale ?? 2)} onChange={(e) => set('scale', Number(e.target.value))}>
              <option value="0.5">0.5 — half the size</option>
              <option value="2">2 — twice as big</option>
              <option value="4">4 — four times as big</option>
            </select>
          </label>
          <label>How to fill the new pixels
            <select value={String(p.mode ?? 'bilinear')} onChange={(e) => set('mode', e.target.value)}>
              <option value="nearest">Nearest — copy the nearest pixel (sharp, blocky)</option>
              <option value="bilinear">Bilinear — blend the neighbours (smooth)</option>
            </select>
          </label>
          <p className="hint">Resize learns nothing: it just makes the picture bigger or smaller. Cheap and predictable. If you want the network to <em>decide</em> what the extra detail should be, use an Upsample Conv instead.</p>
        </>
      )}

      {layer.type === 'convtranspose' && (
        <>
          <label>Filters (feature maps coming out)
            <input type="number" min="1" max="512" value={Number(p.filters ?? 32)} onChange={(e) => set('filters', Number(e.target.value))} />
          </label>
          <label>Kernel
            <input type="number" min="1" max="11" value={Number(p.kernel ?? 4)} onChange={(e) => set('kernel', Number(e.target.value))} />
          </label>
          <label>Stride (how much to grow)
            <input type="number" min="1" max="8" value={Number(p.stride ?? 2)} onChange={(e) => set('stride', Number(e.target.value))} />
          </label>
          <label>Padding
            <input type="number" min="0" max="10" value={Number(p.padding ?? 1)} onChange={(e) => set('padding', Number(e.target.value))} />
          </label>
          <p className="hint">Growing, learned. Each pixel becomes a small patch, and the network learns what belongs in that patch — so the extra detail is invented from what it has seen, not copied. This is the block that makes decoder networks (U-Net style) possible. Output size = (size − 1) × stride − 2 × padding + kernel.</p>
        </>
      )}

      {layer.type === 'pixelshuffle' && (
        <>
        <label>Scale (bigger by this much each way)
          <select value={String(p.scale ?? 2)} onChange={(e) => set('scale', Number(e.target.value))}>
            <option value="2">2 — needs the channel count divisible by 4</option>
            <option value="3">3 — needs it divisible by 9</option>
            <option value="4">4 — needs it divisible by 16</option>
          </select>
        </label>
        <p className="hint">Rearranges channels into pixels: 64 channels at 8×8 become 16 channels at 16×16. Bigger picture, no blur, nothing new to learn — the detail was already there in the channels. CNNbuddy refuses the block (and says why) if the channel count does not divide exactly.</p>
        </>
      )}

      {layer.type === 'globalmaxpool' && (
        <p className="hint">No settings. Like Global Average Pooling, but it keeps the <strong>single strongest</strong> value from each feature map instead of the average, then hands on a flat list. Good when a clue appears once and small — an average would dilute it. The Dense layer after it needs only <strong>channels</strong> inputs.</p>
      )}

      {layer.type === 'adaptivepool' && (
        <>
          <label>Shrink to exactly
            <select value={String(p.size ?? 4)} onChange={(e) => set('size', Number(e.target.value))}>
              <option value="1">1×1 — same as global pooling</option>
              <option value="2">2×2</option>
              <option value="4">4×4 — a common choice before Dense</option>
              <option value="7">7×7 — keeps more detail</option>
              <option value="8">8×8</option>
            </select>
          </label>
          <label>Keep
            <select value={String(p.kind ?? 'avg')} onChange={(e) => set('kind', e.target.value)}>
              <option value="avg">The average of each window</option>
              <option value="max">The strongest value in each window</option>
            </select>
          </label>
          <p className="hint">Pool to a size you choose, whatever came in. Handy when a fixed-size list is needed before a Dense layer, or when you want the same head on pictures of different sizes.</p>
        </>
      )}

      {layer.type === 'groupnorm' && (
        <>
          <label>Groups (how the channels are split up)
            <select value={String(p.groups ?? 4)} onChange={(e) => set('groups', Number(e.target.value))}>
              <option value="1">1 — one group: this becomes Layer Norm</option>
              <option value="2">2</option>
              <option value="4">4 — a sensible default</option>
              <option value="8">8</option>
              <option value="16">16 — closest to Instance Norm</option>
              <option value="32">32 — the paper's default for big models</option>
            </select>
          </label>
          <p className="hint">Rescales the numbers like BatchNorm, but it works inside each picture instead of across the batch — so it stays steady when you train with 2 or 4 pictures at a time, where BatchNorm gets noisy. The channel count has to divide by the group count; after a Flatten it becomes Layer Norm over the list.</p>
        </>
      )}

      {layer.type === 'alphadropout' && (
        <>
        <label>Drop rate (0.0 – 0.8)
          <input type="number" step="0.05" min="0" max="0.8" value={Number(p.rate ?? 0.2)} onChange={(e) => set('rate', Number(e.target.value))} />
        </label>
        <p className="hint">Dropout that keeps the average and the spread of the numbers the same after switching some off — which is what a SELU gate needs. Plain Dropout with SELU throws that balance away, so use this one after SELU.</p>
        </>
      )}

      {layer.type === 'gaussnoise' && (
        <>
        <label>Noise strength (standard deviation)
          <input type="number" step="0.01" min="0" max="1" value={Number(p.std ?? 0.05)} onChange={(e) => set('std', Number(e.target.value))} />
        </label>
        <p className="hint">Adds a little random fuzz <strong>while training only</strong>. The model cannot lean on exact pixel values, so it learns the shape of the thing instead. When you use the trained model, the noise is off — predictions are steady, and the exported code shows why. Start at 0.05; go up to 0.15 on a small dataset where memorising is the risk.</p>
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
