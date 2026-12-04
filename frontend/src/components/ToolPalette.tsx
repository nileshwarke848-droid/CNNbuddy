import { useMemo, useState } from 'react'
import { TOOLS, TOOL_CATEGORIES, Tool, TOOL_COUNT } from '../lib/tools'

interface Props {
  onTool: (tool: Tool) => void
}

/* Drawers open on a fresh visit: the ones a first model actually needs. */
const OPEN_BY_DEFAULT = ['essentials', 'see', 'gate', 'size']

export default function ToolPalette({ onTool }: Props) {
  const [query, setQuery] = useState('')
  const [open, setOpen] = useState<Set<string>>(new Set(OPEN_BY_DEFAULT))

  const q = query.trim().toLowerCase()
  const filtered = useMemo(
    () =>
      TOOLS.filter(
        (t) =>
          !q ||
          t.label.toLowerCase().includes(q) ||
          t.desc.toLowerCase().includes(q) ||
          t.cat.includes(q) ||
          (t.badge ?? '').toLowerCase().includes(q)
      ),
    [q]
  )
  const byCat = useMemo(() => {
    const m = new Map<string, Tool[]>()
    for (const t of filtered) {
      if (!m.has(t.cat)) m.set(t.cat, [])
      m.get(t.cat)!.push(t)
    }
    return m
  }, [filtered])

  const toggle = (id: string) =>
    setOpen((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })

  const isSearching = q.length > 0

  return (
    <div className="panel tool-rail">
      <div className="tool-rail-head">
        <h3>🧰 The Toolbox <span className="tool-count">{TOOL_COUNT} tools</span></h3>
        <input
          className="tool-search"
          type="search"
          placeholder="Search tools… (e.g. conv, pool, relu)"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Search tools"
        />
        <p className="tool-legend" title="Every block keeps its family colour on the canvas too">
          Blocks are grouped by <strong>what they do</strong>, and each group has its own colour —
          the same colour the block wears on the canvas.
        </p>
      </div>

      <div className="tool-scroll">
        {TOOL_CATEGORIES.filter((c) => byCat.get(c.id)?.length).map((cat) => {
          const items = byCat.get(cat.id)!
          const expanded = isSearching || open.has(cat.id)
          return (
            <div key={cat.id} className="tool-cat" style={{ '--cat-color': cat.color } as React.CSSProperties}>
              <button
                className="tool-cat-head"
                onClick={() => toggle(cat.id)}
                aria-expanded={expanded}
                title={cat.blurb}
              >
                <span className="tool-cat-chev" data-open={expanded}>›</span>
                <span className="tool-cat-swatch" aria-hidden="true" />
                <span className="tool-cat-label">{cat.label}</span>
                <span className="tool-cat-n">{items.length}</span>
              </button>
              {expanded && (
                <>
                  <p className="tool-cat-blurb">{cat.blurb}</p>
                  <div className="tool-grid">
                    {items.map((tool) => {
                      const soon = tool.kind === 'soon'
                      return (
                        <button
                          key={tool.id}
                          className={`tool-btn ${soon ? 'tool-soon' : ''}`}
                          title={soon ? `${tool.desc} — coming soon` : tool.desc}
                          onClick={() => onTool(tool)}
                          aria-disabled={soon}
                        >
                          <span className="tool-icon" style={{ background: `${tool.color}1A`, color: tool.color }}>{tool.icon}</span>
                          <span className="tool-label">{tool.label}</span>
                          {tool.badge && <span className={`tool-badge ${tool.badge.toLowerCase()}`}>{tool.badge}</span>}
                        </button>
                      )
                    })}
                  </div>
                </>
              )}
            </div>
          )
        })}
        {filtered.length === 0 && <p className="hint" style={{ padding: '14px 4px' }}>No tools match “{query}”. Try “conv”, “pool”, “relu”…</p>}
      </div>
    </div>
  )
}
