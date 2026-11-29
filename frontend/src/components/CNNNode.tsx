import { memo, useEffect, useRef } from 'react'
import { Handle, Position, NodeProps } from '@xyflow/react'

export interface FilterThumbs { filters?: number[][][] }

interface CnnNodeData extends FilterThumbs {
  icon: string
  label: string
  color?: string
  chips: string[]
  inShape?: string
  outShape?: string
  trained?: boolean
  selected?: boolean
  invalid?: string
  [key: string]: unknown
}

function FilterThumb({ grid }: { grid: number[][] }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const size = 15 // upscaled draw size per cell
    canvas.width = 12 * size
    canvas.height = 12 * size
    for (let y = 0; y < 12; y++) {
      for (let x = 0; x < 12; x++) {
        const v = Math.max(0, Math.min(1, grid[y][x]))
        // warm grayscale — pretty on cream
        const r = Math.round(255 - v * 215)
        const g = Math.round(248 - v * 205)
        const b = Math.round(238 - v * 195)
        ctx.fillStyle = `rgb(${r},${g},${b})`
        ctx.fillRect(x * size, y * size, size, size)
      }
    }
  }, [grid])
  return <canvas ref={ref} className="cnn-thumb" />
}

export default memo(function CNNNode({ data }: NodeProps) {
  const d = data as CnnNodeData
  return (
    <div className={`cnn-node ${d.selected ? 'cnn-node-selected' : ''} ${d.invalid ? 'cnn-node-invalid' : ''}`} title={d.invalid}>
      <div className="cnn-node-accent" style={{ background: d.color ?? '#C9BBA3' }} />
      <Handle type="target" position={Position.Top} className="cnn-handle" />
      <div className="cnn-node-head">
        <span className="cnn-node-icon">{d.icon}</span>
        <span className="cnn-node-label">{d.label}</span>
        {d.trained && <span className="cnn-node-dot" title="Trained weights loaded" />}
      </div>
      {d.chips.length > 0 && (
        <div className="cnn-node-chips">
          {d.chips.map((c, i) => <span key={i} className="cnn-chip">{c}</span>)}
        </div>
      )}
      {d.outShape && (
        <div className="cnn-node-shape">
          <span>{d.inShape}</span>
          <span className="cnn-arrow">→</span>
          <span className="cnn-shape-strong">{d.outShape}</span>
        </div>
      )}
      {d.filters && d.filters.length > 0 && (
        <div className="cnn-thumbs">
          {d.filters.slice(0, 6).map((f, i) => <FilterThumb key={i} grid={f} />)}
        </div>
      )}
      <Handle type="source" position={Position.Bottom} className="cnn-handle" />
    </div>
  )
})
