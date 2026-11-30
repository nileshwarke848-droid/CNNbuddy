import { useEffect, useMemo, useRef, useState } from 'react'
import { TOOLS, Tool } from '../lib/tools'
import type { View } from '../App'

interface Props {
  onClose: () => void
  onTool: (tool: Tool) => void
  onNavigate: (view: View) => void
  onExport: (kind: 'pytorch' | 'keras' | 'script' | 'ddp' | 'pipe') => void
  onSave: () => void
  onTrain: () => void
  onNewProject: () => void
}

interface Item {
  id: string
  label: string
  hint: string
  icon: string
  run: () => void
  keywords: string
}

export default function CommandPalette(props: Props) {
  const [query, setQuery] = useState('')
  const [index, setIndex] = useState(0)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => { inputRef.current?.focus() }, [])

  const items = useMemo<Item[]>(() => {
    const nav: Item[] = [
      { id: 'nav-home', label: 'Go Home', hint: 'View', icon: '⌂', run: () => props.onNavigate('home'), keywords: 'home start' },
      { id: 'nav-maker', label: 'Go to CNN Maker', hint: 'View', icon: '🎨', run: () => props.onNavigate('maker'), keywords: 'maker canvas build editor' },
      { id: 'nav-combiner', label: 'Go to Combiner', hint: 'View', icon: '🧬', run: () => props.onNavigate('combiner'), keywords: 'combine merge stack presets' },
      { id: 'nav-layers', label: 'Go to Layers Editor', hint: 'View', icon: '🧱', run: () => props.onNavigate('layers'), keywords: 'layers edit reorder registry my models' },
      { id: 'nav-agent', label: 'Go to My Agent', hint: 'View', icon: '🤖', run: () => props.onNavigate('agent'), keywords: 'agent chatbot chat gpt ai assistant' },
      { id: 'nav-game', label: 'Go to Game Lab', hint: 'View', icon: '🎮', run: () => props.onNavigate('game'), keywords: 'game rl reinforcement play' },
      { id: 'nav-groups', label: 'Open Home Computer Groups', hint: 'View', icon: '👥', run: () => props.onNavigate('groups'), keywords: 'groups LAN computers sync messages' },
      { id: 'nav-guide', label: 'Open Guide', hint: 'View', icon: '📖', run: () => props.onNavigate('guide'), keywords: 'guide help docs learn' },
      { id: 'nav-faq', label: 'Open FAQ', hint: 'View', icon: '❓', run: () => props.onNavigate('faq'), keywords: 'faq questions help' },
    ]
    const actions: Item[] = [
      { id: 'act-train', label: 'Train this network', hint: 'Action', icon: '▶', run: () => props.onTrain(), keywords: 'train run fit learn' },
      { id: 'act-save', label: 'Save project (.cnnbuddy.json)', hint: 'Action', icon: '💾', run: () => props.onSave(), keywords: 'save download project' },
      { id: 'act-export-pt', label: 'Export PyTorch code', hint: 'Action', icon: '🐍', run: () => props.onExport('pytorch'), keywords: 'export pytorch python pt' },
      { id: 'act-export-keras', label: 'Export Keras code', hint: 'Action', icon: '🚀', run: () => props.onExport('keras'), keywords: 'export keras tensorflow tf' },
      { id: 'act-export-script', label: 'Export runnable training script', hint: 'Action', icon: '🏋️', run: () => props.onExport('script'), keywords: 'export train script runnable pytorch training' },
      { id: 'act-export-ddp', label: 'Export DDP multi-PC training script', hint: 'Action', icon: '🌐', run: () => props.onExport('ddp'), keywords: 'export ddp distribute multi pc lan nodes distributed torchrun group friends' },
      { id: 'act-export-pipe', label: 'Export Pipeline multi-PC script (model split across nodes)', hint: 'Action', icon: '🧩', run: () => props.onExport('pipe'), keywords: 'export pipeline pipe shard split parts model multi pc lan stage layers weak strong gpus combine ram big model' },
      { id: 'act-new', label: 'New blank project', hint: 'Action', icon: '➕', run: () => props.onNewProject(), keywords: 'new blank project clear' },
    ]
    const tools: Item[] = TOOLS.filter((t) => t.kind !== 'soon').map((t) => ({
      id: `tool-${t.id}`,
      label: `Add ${t.label}`,
      hint: t.cat,
      icon: t.icon,
      run: () => props.onTool(t),
      keywords: `${t.label} ${t.desc} ${t.cat} add`,
    }))
    return [...nav, ...actions, ...tools]
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const q = query.trim().toLowerCase()
  const matches = useMemo(
    () => (q ? items.filter((i) => i.keywords.toLowerCase().includes(q) || i.label.toLowerCase().includes(q)).slice(0, 14) : items.slice(0, 14)),
    [items, q]
  )

  useEffect(() => { setIndex(0) }, [q])

  const run = (item: Item) => {
    item.run()
    props.onClose()
  }

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); setIndex((i) => Math.min(matches.length - 1, i + 1)) }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setIndex((i) => Math.max(0, i - 1)) }
    else if (e.key === 'Enter' && matches[index]) { e.preventDefault(); run(matches[index]) }
    else if (e.key === 'Escape') { e.preventDefault(); props.onClose() }
  }

  return (
    <div className="cmdk-overlay" onClick={props.onClose} role="dialog" aria-modal="true" aria-label="Command palette">
      <div className="cmdk-panel" onClick={(e) => e.stopPropagation()}>
        <input
          ref={inputRef}
          className="cmdk-input"
          type="text"
          placeholder="Type a command or a layer… (conv, train, export, combiner)"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={onKey}
          aria-label="Search commands"
        />
        <div className="cmdk-list" role="listbox">
          {matches.length === 0 && <div className="cmdk-empty">Nothing matches “{query}” — try “conv”, “train”, “export”…</div>}
          {matches.map((item, i) => (
            <button
              key={item.id}
              className={`cmdk-item ${i === index ? 'active' : ''}`}
              onClick={() => run(item)}
              onMouseEnter={() => setIndex(i)}
              role="option"
              aria-selected={i === index}
            >
              <span className="cmdk-icon">{item.icon}</span>
              <span className="cmdk-label">{item.label}</span>
              <span className="cmdk-hint">{item.hint}</span>
            </button>
          ))}
        </div>
        <div className="cmdk-footer"><span>↑↓ move</span><span>↵ run</span><span>esc close</span></div>
      </div>
    </div>
  )
}
