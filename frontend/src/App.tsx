import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  ReactFlow,
  Background,
  Controls,
  Node,
  Edge,
  addEdge,
  useNodesState,
  useEdgesState,
  Connection
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'

import { LayerNode, LayerType, LAYER_META, defaultModel, uid, TrainSettings, TrainPoint, generatePythonCode, generateKerasCode } from './lib/types'
import LayerPalette from './components/LayerPalette'
import PropertiesPanel from './components/PropertiesPanel'
import TrainingPanel from './components/TrainingPanel'
import ResultsChart from './components/ResultsChart'

const API = '/api'

export default function App() {
  const [layers, setLayers] = useState<LayerNode[]>(defaultModel)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [settings, setSettings] = useState<TrainSettings>({
    dataset: 'mnist',
    epochs: 5,
    batchSize: 32,
    learningRate: 0.001,
    optimizer: 'adam'
  })
  const [training, setTraining] = useState(false)
  const [history, setHistory] = useState<TrainPoint[]>([])
  const [logs, setLogs] = useState<string[]>([])
  const [backendOnline, setBackendOnline] = useState(false)
  const [projectName, setProjectName] = useState('My First CNN')
  const [toast, setToast] = useState('')

  // Check backend
  useEffect(() => {
    fetch(`${API}/health`)
      .then((r) => r.ok && setBackendOnline(true))
      .catch(() => setBackendOnline(false))
  }, [])

  const showToast = (msg: string) => {
    setToast(msg)
    setTimeout(() => setToast(''), 2500)
  }

  const log = (msg: string) => setLogs((l) => [...l, `[${new Date().toLocaleTimeString()}] ${msg}`])

  // React Flow nodes from layers (vertical stack)
  const nodes: Node[] = useMemo(
    () =>
      layers.map((l, i) => ({
        id: l.id,
        data: { label: `${LAYER_META[l.type].icon} ${l.label}` },
        position: { x: 120, y: i * 90 },
        style: {
          background: LAYER_META[l.type].color,
          color: 'white',
          borderRadius: 10,
          fontWeight: 600,
          fontSize: 13,
          width: 160,
          textAlign: 'center' as const,
          border: selectedId === l.id ? '3px solid #111' : '2px solid transparent'
        }
      })),
    [layers, selectedId]
  )

  const edges: Edge[] = useMemo(
    () =>
      layers.slice(1).map((l, i) => ({
        id: `e-${layers[i].id}-${l.id}`,
        source: layers[i].id,
        target: l.id,
        animated: true
      })),
    [layers]
  )

  const [rfNodes, setRfNodes, onNodesChange] = useNodesState(nodes)
  const [rfEdges, setRfEdges, onEdgesChange] = useEdgesState(edges)

  useEffect(() => {
    setRfNodes(nodes)
  }, [nodes, setRfNodes])

  useEffect(() => {
    setRfEdges(edges)
  }, [edges, setRfEdges])

  const onConnect = useCallback(
    (params: Connection) => setRfEdges((eds) => addEdge(params, eds)),
    [setRfEdges]
  )

  const addLayer = (type: LayerType) => {
    const meta = LAYER_META[type]
    const node: LayerNode = { id: uid(), type, label: meta.label, params: { ...meta.defaults } }
    setLayers((prev) => [...prev, node])
    setSelectedId(node.id)
    showToast(`${meta.label} added!`)
  }

  const updateLayer = (id: string, params: Record<string, number | string>) => {
    setLayers((prev) => prev.map((l) => (l.id === id ? { ...l, params } : l)))
  }

  const deleteLayer = (id: string) => {
    setLayers((prev) => prev.filter((l) => l.id !== id))
    if (selectedId === id) setSelectedId(null)
  }

  const moveLayer = (id: string, dir: -1 | 1) => {
    setLayers((prev) => {
      const idx = prev.findIndex((l) => l.id === id)
      const swap = idx + dir
      if (idx < 0 || swap < 0 || swap >= prev.length) return prev
      const copy = [...prev]
      ;[copy[idx], copy[swap]] = [copy[swap], copy[idx]]
      return copy
    })
  }

  const selectedLayer = layers.find((l) => l.id === selectedId) || null

  // ---- Training ----
  const simulateTraining = async () => {
    log('Demo mode: simulating training (backend offline)')
    setHistory([])
    let loss = 2.3
    let acc = 0.1
    for (let epoch = 1; epoch <= settings.epochs; epoch++) {
      await new Promise((r) => setTimeout(r, 600))
      loss = Math.max(0.05, loss * 0.72 + Math.random() * 0.05)
      acc = Math.min(0.99, acc + 0.12 + Math.random() * 0.08)
      setHistory((h) => [...h, { epoch, loss: Number(loss.toFixed(4)), accuracy: Number(acc.toFixed(4)) }])
      log(`Epoch ${epoch}/${settings.epochs} — loss ${loss.toFixed(4)}, acc ${(acc * 100).toFixed(1)}%`)
    }
    log('✅ Demo training complete!')
  }

  const train = async () => {
    setTraining(true)
    setHistory([])
    try {
      const res = await fetch(`${API}/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ layers, settings })
      })
      if (!res.ok) throw new Error('Backend error')
      const reader = res.body!.getReader()
      const decoder = new TextDecoder()
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        const chunk = decoder.decode(value)
        for (const line of chunk.split('\n')) {
          if (!line.trim()) continue
          try {
            const data = JSON.parse(line)
            if (data.type === 'epoch') {
              setHistory((h) => [...h, data.point])
              log(`Epoch ${data.point.epoch} — loss ${data.point.loss}, acc ${(data.point.accuracy * 100).toFixed(1)}%`)
            }
            if (data.type === 'done') log(`✅ Training complete! Final accuracy ${(data.accuracy * 100).toFixed(1)}%`)
            if (data.type === 'error') log(`❌ ${data.message}`)
          } catch {}
        }
      }
    } catch {
      await simulateTraining()
    } finally {
      setTraining(false)
    }
  }

  // ---- Save / Load / Export ----
  const saveProject = () => {
    const blob = new Blob([JSON.stringify({ name: projectName, layers, settings }, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${projectName.replace(/\s+/g, '_')}.cnnbuddy.json`
    a.click()
    URL.revokeObjectURL(url)
    showToast('Project saved! 💾')
  }

  const loadProject = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    file.text().then((text) => {
      try {
        const data = JSON.parse(text)
        setLayers(data.layers)
        setSettings(data.settings)
        setProjectName(data.name || 'Loaded Project')
        showToast('Project loaded! 📂')
      } catch {
        showToast('Invalid project file ❌')
      }
    })
  }

  const download = (filename: string, content: string) => {
    const blob = new Blob([content], { type: 'text/plain' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = filename
    a.click()
    URL.revokeObjectURL(url)
  }

  const exportCode = async (kind: 'pytorch' | 'keras') => {
    if (backendOnline) {
      try {
        const res = await fetch(`${API}/export`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ layers, kind })
        })
        const data = await res.json()
        download(data.filename, data.code)
        showToast(`Exported ${data.filename}! 📤`)
        return
      } catch {}
    }
    const code = kind === 'pytorch' ? generatePythonCode(layers) : generateKerasCode(layers)
    download(kind === 'pytorch' ? 'model_pytorch.py' : 'model_keras.py', code)
    showToast('Code exported! 📤')
  }

  return (
    <div className="app">
      {/* Top bar */}
      <header className="topbar">
        <div className="brand">
          <span className="logo">🧠</span>
          <div>
            <strong>CNNbuddy</strong>
            <small>Visual CNN Builder</small>
          </div>
        </div>
        <input
          className="project-name"
          value={projectName}
          onChange={(e) => setProjectName(e.target.value)}
          placeholder="Project name"
        />
        <div className="top-actions">
          <button onClick={saveProject}>💾 Save</button>
          <label className="btn-label">
            📂 Load
            <input type="file" accept=".json" onChange={loadProject} hidden />
          </label>
          <button onClick={() => exportCode('pytorch')}>📤 PyTorch .py</button>
          <button onClick={() => exportCode('keras')}>📤 Keras .py</button>
          <span className={`badge ${backendOnline ? 'online' : 'offline'}`}>
            {backendOnline ? '● Backend ON' : '○ Demo mode'}
          </span>
        </div>
      </header>

      {/* Main layout */}
      <div className="layout">
        <aside className="left">
          <LayerPalette onAdd={addLayer} />
          <div className="panel model-summary">
            <h3>🏗 Your Model</h3>
            <p>{layers.length} layers</p>
            <ol>
              {layers.map((l) => (
                <li key={l.id} onClick={() => setSelectedId(l.id)} className={selectedId === l.id ? 'active' : ''}>
                  {LAYER_META[l.type].icon} {l.label}
                </li>
              ))}
            </ol>
          </div>
        </aside>

        <main className="canvas-wrap">
          <div className="canvas-header">
            <span>🎨 Canvas — click a layer to edit it</span>
            <button onClick={() => setLayers(defaultModel())}>↺ Reset to starter CNN</button>
          </div>
          <ReactFlow
            nodes={rfNodes}
            edges={rfEdges}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            onNodeClick={(_, node) => setSelectedId(node.id)}
            fitView
          >
            <Background />
            <Controls />
          </ReactFlow>
        </main>

        <aside className="right">
          <PropertiesPanel layer={selectedLayer} onUpdate={updateLayer} onDelete={deleteLayer} onMove={moveLayer} />
          <TrainingPanel
            settings={settings}
            onChange={setSettings}
            training={training}
            onTrain={train}
            backendOnline={backendOnline}
          />
          <ResultsChart data={history} logs={logs} />
        </aside>
      </div>

      {toast && <div className="toast">{toast}</div>}
    </div>
  )
}
