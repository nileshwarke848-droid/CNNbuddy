import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ReactFlow,
  Background,
  Controls,
  Node,
  Edge,
  addEdge,
  useNodesState,
  useEdgesState,
  Connection,
  NodeTypes
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import './components/modes.css'

import { LayerNode, LayerType, LAYER_META, uid, TrainSettings, TrainPoint, generatePythonCode, generateKerasCode, generateTrainingScript, generateDdpTrainingScript, generatePipelineTrainingScript } from './lib/types'
import { PRESET_MODELS } from './lib/tools'
import { datasetMeta, simulateShapes } from './lib/simulate'
import { FALLBACK_GUIDE, FALLBACK_FAQ, FALLBACK_ABOUT, GuideData, FaqItem } from './lib/content'
import { loadRegistry, saveToRegistry, cloneLayers, SavedModel } from './lib/registry'
import { Tool } from './lib/tools'
import ToolPalette from './components/ToolPalette'
import HomeView from './components/HomeView'
import ModeSelect from './components/ModeSelect'
import LlmWorkspace from './components/LlmWorkspace'
import CodingWorkspace from './components/CodingWorkspace'
import SandboxBrowserWorkspace from './components/SandboxBrowserWorkspace'
import LayersEditor from './components/LayersEditor'
import CombinerView from './components/CombinerView'
import PropertiesPanel from './components/PropertiesPanel'
import TrainingPanel from './components/TrainingPanel'
import ResultsChart from './components/ResultsChart'
import GradCamPanel from './components/GradCamPanel'
import AgentStudio from './components/AgentStudio'
import CommandPalette from './components/CommandPalette'
import GuideView from './components/GuideView'
import UseMyModel from './components/UseMyModel'
import FaqView from './components/FaqView'
import GameLab from './components/GameLab'
import LanGroups from './components/LanGroups'
import LanTraining from './components/LanTraining'
import LocalVault from './components/LocalVault'
import CNNNode from './components/CNNNode'
import { CustomDataset } from './components/CustomDatasets'

const API = '/api'
const STORAGE_KEY = 'cnnbuddy.project'
const COMPACT_LAYOUT_QUERY = '(max-width: 1120px)'
const FIT_VIEW_OPTIONS = { padding: 0.12, maxZoom: 1 }

function useMediaQuery(query: string) {
  const [matches, setMatches] = useState(() => typeof window !== 'undefined' && window.matchMedia(query).matches)

  useEffect(() => {
    const media = window.matchMedia(query)
    const update = () => setMatches(media.matches)
    update()
    media.addEventListener('change', update)
    return () => media.removeEventListener('change', update)
  }, [query])

  return matches
}

export type View = 'mode-select' | 'home' | 'llm' | 'maker' | 'layers' | 'combiner' | 'predict' | 'agent' | 'coding' | 'sandbox-browser' | 'game' | 'groups' | 'lan-training' | 'vault' | 'guide' | 'faq'

const defaultSettings: TrainSettings = {
  dataset: '',
  epochs: 5,
  batchSize: 32,
  learningRate: 0.001,
  optimizer: 'adam',
  lrSchedule: 'none',
  cpuThreads: 2
}

function sanitizeLayers(value: unknown): LayerNode[] | null {
  if (!Array.isArray(value)) return null
  const out: LayerNode[] = []
  for (const raw of value) {
    if (!raw || typeof raw !== 'object') continue
    const t = (raw as any).type
    if (!Object.keys(LAYER_META).includes(t)) continue
    const meta = LAYER_META[t as LayerType]
    const params = typeof (raw as any).params === 'object' && (raw as any).params !== null ? { ...(raw as any).params } : { ...meta.defaults }
    out.push({ id: String((raw as any).id ?? uid()), type: t as LayerType, label: String((raw as any).label ?? meta.label), params })
  }
  return out
}

function loadStoredProject() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    const data = JSON.parse(raw)
    const layers = sanitizeLayers(data.layers)
    if (!layers) return null
    return { ...data, layers }
  } catch {
    return null
  }
}

const nodeTypes: NodeTypes = { cnn: CNNNode }

const crumbFor: Record<View, string> = {
  'mode-select': 'Choose a workspace',
  home: 'Small–Mid Models',
  llm: 'LLMs & Agents',
  maker: 'Studio › CNN Maker',
  layers: 'Studio › Layers Editor',
  combiner: 'Studio › Combiner',
  predict: 'Studio › Use my model',
  agent: 'Studio › My Agent',
  coding: 'LLMs & Agents › Local coding workspace',
  'sandbox-browser': 'LLMs & Agents › Sandbox browser',
  game: 'Play › Game Lab',
  groups: 'Play › Home computer groups',
  'lan-training': 'Play › LAN training',
  vault: 'Projects › Local encrypted vault',
  guide: 'Learn › Guide',
  faq: 'Learn › FAQ',
}

export default function App() {
  const stored = useMemo(() => loadStoredProject(), [])
  const [layers, setLayers] = useState<LayerNode[]>(() => stored?.layers ?? [])
  const [settings, setSettings] = useState<TrainSettings>(() => stored?.settings ?? defaultSettings)
  const [projectName, setProjectName] = useState<string>(() => stored?.name ?? 'Untitled Model')
  const [vaultSessionToken, setVaultSessionToken] = useState<string | null>(null)
  const [vaultUsername, setVaultUsername] = useState<string | null>(null)

  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [training, setTraining] = useState(false)
  const [history, setHistory] = useState<TrainPoint[]>([])
  /* 'mae' once a spreadsheet run starts estimating a number — the results chart
     and verdict then talk about average error instead of accuracy. */
  const [trainMetric, setTrainMetric] = useState<'accuracy' | 'mae'>('accuracy')
  const [logs, setLogs] = useState<string[]>([])
  const [backendOnline, setBackendOnline] = useState(false)
  const [toast, setToast] = useState('')
  const [view, setView] = useState<View>('mode-select')
  const [navOpen, setNavOpen] = useState(false)
  const compactLayout = useMediaQuery(COMPACT_LAYOUT_QUERY)

  useEffect(() => { setNavOpen(false) }, [view])

  const [registryModels, setRegistryModels] = useState<SavedModel[]>(() => loadRegistry())
  const reloadRegistry = useCallback(() => setRegistryModels(loadRegistry()), [])

  const [datasets, setDatasets] = useState<CustomDataset[]>([])
  const [guide, setGuide] = useState<GuideData>(FALLBACK_GUIDE)
  const [faq, setFaq] = useState<FaqItem[]>(FALLBACK_FAQ)
  const [about, setAbout] = useState(FALLBACK_ABOUT)
  const [weights, setWeights] = useState<{ trained: boolean; params: number; layers: any[] } | null>(null)
  const [weightsLoading, setWeightsLoading] = useState(false)

  /* Undo / redo — architecture changes only (weights & runs are not undoable) */
  const pastRef = useRef<LayerNode[][]>([])
  const futureRef = useRef<LayerNode[][]>([])
  const lastLayersRef = useRef<LayerNode[]>(layers)
  const skipHistoryRef = useRef(false)
  const [undoTick, setUndoTick] = useState(0)
  const [paletteOpen, setPaletteOpen] = useState(false)
  const [exportAsk, setExportAsk] = useState<null | 'pytorch' | 'keras'>(null)

  useEffect(() => {
    if (skipHistoryRef.current) {
      skipHistoryRef.current = false
      lastLayersRef.current = layers
      return
    }
    if (layers === lastLayersRef.current) return
    pastRef.current = [...pastRef.current.slice(-49), cloneForHistory(lastLayersRef.current)]
    futureRef.current = []
    lastLayersRef.current = layers
    setUndoTick((t) => t + 1)
  }, [layers])

  const cloneForHistory = (ls: LayerNode[]) => ls.map((l) => ({ ...l, params: { ...l.params } }))

  const undoLayers = useCallback(() => {
    const past = pastRef.current
    if (past.length === 0) { showToast('Nothing to undo'); return }
    const prev = past[past.length - 1]
    skipHistoryRef.current = true
    pastRef.current = past.slice(0, -1)
    futureRef.current = [cloneForHistory(lastLayersRef.current), ...futureRef.current].slice(0, 50)
    lastLayersRef.current = prev
    setLayers(cloneForHistory(prev))
    setWeights(null)
    setSelectedId(null)
    setUndoTick((t) => t + 1)
  }, [])

  const redoLayers = useCallback(() => {
    const future = futureRef.current
    if (future.length === 0) { showToast('Nothing to redo'); return }
    const next = future[0]
    skipHistoryRef.current = true
    futureRef.current = future.slice(1)
    pastRef.current = [...pastRef.current, cloneForHistory(lastLayersRef.current)]
    lastLayersRef.current = next
    setLayers(cloneForHistory(next))
    setWeights(null)
    setSelectedId(null)
    setUndoTick((t) => t + 1)
  }, [])

  /* Keep latest undo/redo for the global key handler */
  const undoRef = useRef(undoLayers)
  const redoRef = useRef(redoLayers)
  undoRef.current = undoLayers
  redoRef.current = redoLayers

  const canUndo = undoTick >= 0 && pastRef.current.length > 0
  const canRedo = undoTick >= 0 && futureRef.current.length > 0

  useEffect(() => {
    const isEditable = (t: EventTarget | null) => {
      const el = t as HTMLElement | null
      if (!el || !el.tagName) return false
      const tag = el.tagName
      return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable
    }
    const onKey = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey
      const key = e.key.toLowerCase()
      if (mod && key === 'k') { e.preventDefault(); setPaletteOpen((v) => !v); return }
      if (e.key === 'Escape') { setPaletteOpen(false); setNavOpen(false); return }
      if (isEditable(e.target)) return
      if (mod && !e.shiftKey && key === 'z') { e.preventDefault(); undoRef.current() }
      else if (mod && ((e.shiftKey && key === 'z') || key === 'y')) { e.preventDefault(); redoRef.current() }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  /* Connectivity + content from backend */
  useEffect(() => {
    fetch(`${API}/health`)
      .then((r) => r.ok && setBackendOnline(true))
      .catch(() => setBackendOnline(false))
    fetch(`${API}/guide`).then((r) => r.ok ? r.json() : null).then((d) => d && setGuide(d)).catch(() => {})
    fetch(`${API}/faq`).then((r) => r.ok ? r.json() : null).then((d) => d?.items && setFaq(d.items)).catch(() => {})
    fetch(`${API}/about`).then((r) => r.ok ? r.json() : null).then((d) => d && setAbout(d)).catch(() => {})
  }, [])

  const refreshDatasets = useCallback(async () => {
    try {
      const res = await fetch(`${API}/datasets`)
      if (!res.ok) return
      const data = await res.json()
      setDatasets([...(data.custom || []), ...(data.csv || [])])
    } catch { /* backend offline */ }
  }, [])

  useEffect(() => { if (backendOnline) refreshDatasets() }, [backendOnline, refreshDatasets])

  /* Autosave project locally */
  useEffect(() => {
    const t = setTimeout(() => {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify({ name: projectName, layers, settings }))
      } catch {}
    }, 400)
    return () => clearTimeout(t)
  }, [layers, settings, projectName])

  const showToast = (msg: string) => {
    setToast(msg)
    setTimeout(() => setToast(''), 2800)
  }

  const scrollMakerTo = (id: string) => {
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    document.getElementById(id)?.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' })
  }

  const handleVaultSessionChange = useCallback((token: string | null, username: string | null) => {
    setVaultSessionToken(token)
    setVaultUsername(username)
  }, [])

  const loadVaultProject = useCallback((backup: any) => {
    const clean = sanitizeLayers(backup?.layers)
    if (!clean || !backup?.settings || typeof backup.settings !== 'object') {
      setToast('That backup is not a valid CNNbuddy project.')
      setTimeout(() => setToast(''), 2800)
      return
    }
    setProjectName(String(backup.projectName || 'Recovered project').slice(0, 120))
    setLayers(clean)
    setSettings({ ...defaultSettings, ...backup.settings })
    setWeights(null)
    setHistory([])
    setView('maker')
    setToast('Local project backup loaded.')
    setTimeout(() => setToast(''), 2800)
  }, [])

  const log = (msg: string) => setLogs((l) => [...l, `[${new Date().toLocaleTimeString()}] ${msg}`])

  /* Simulated tensor shapes flow through the network */
  const shapeSteps = useMemo(() => simulateShapes(layers, datasetMeta(settings.dataset)), [layers, settings.dataset])

  /* Weights lookup by canvas layer index */
  const weightsByIndex = useMemo(() => {
    const map = new Map<number, any>()
    for (const w of weights?.layers ?? []) {
      if (typeof w.layerIndex === 'number' && w.layerIndex >= 0) map.set(w.layerIndex, w)
    }
    return map
  }, [weights])

  const loadWeights = useCallback(async (targetLayers: LayerNode[] = layers) => {
    if (!backendOnline) { showToast('Backend offline — weights need the Python engine'); return }
    setWeightsLoading(true)
    try {
      const res = await fetch(`${API}/weights`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ layers: targetLayers, dataset: settings.dataset })
      })
      if (!res.ok) throw new Error('weights unavailable')
      const data = await res.json()
      if (data.note) {
        setWeights(null)
        showToast(data.note)
      } else {
        setWeights(data)
      }
    } catch {
      setWeights(null)
      showToast('Weights unavailable — is the backend running?')
    } finally {
      setWeightsLoading(false)
    }
  }, [backendOnline, layers, settings.dataset])

  const importLanModel = useCallback(async (model: any, mode: 'replace' | 'match') => {
    let targetLayers = layers
    let targetSettings = settings
    if (mode === 'replace') {
      targetLayers = model.layers.map((layer: any) => {
        const type = layer.type as LayerType
        const meta = LAYER_META[type]
        if (!meta) throw new Error(`The imported model contains an unsupported layer: ${String(layer.type)}`)
        return { id: uid(), type, label: String(layer.label || meta.label), params: { ...meta.defaults, ...(layer.params || {}) } }
      })
      targetSettings = { ...defaultSettings, ...model.settings, dataset: model.dataset }
      pastRef.current = []
      futureRef.current = []
      skipHistoryRef.current = true
      lastLayersRef.current = targetLayers
      setLayers(targetLayers)
      setSettings(targetSettings)
      setProjectName(`LAN model ${String(model.sessionId).slice(0, 8)}`)
      setSelectedId(null)
      setHistory([])
      setLogs([])
      setUndoTick((tick) => tick + 1)
    }

    let inspected = null
    try {
      const response = await fetch(`${API}/weights`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ layers: targetLayers, dataset: targetSettings.dataset }),
      })
      if (response.ok) inspected = await response.json()
    } catch { /* The bundle was installed; weights can be inspected again from the Maker. */ }
    setWeights(inspected?.trained ? inspected : null)
    setView('maker')
    showToast(inspected?.trained
      ? `Imported trained model — validation accuracy ${(model.metrics?.valAccuracy * 100).toFixed(1)}%`
      : 'Model imported. Refresh weights from the Maker to inspect it.')
  }, [layers, settings])

  /* Initial + after-train weights */
  useEffect(() => { if (backendOnline) loadWeights() /* eslint-disable-next-line */ }, [backendOnline])

  const chipsFor = (l: LayerNode): string[] => {
    const p = l.params
    switch (l.type) {
      case 'resblock': return [`${p.filters} filters`, `stride ${p.stride ?? 1}`, 'skip +']
      case 'gap': return ['global average', '→ 1×1']
      case 'seblock': return [`÷${p.reduction ?? 8}`, 'channel gate']
      case 'spatialattention': return [`${p.kernel ?? 7}×${p.kernel ?? 7} mask`, 'where to look']
      case 'bottleneck': return [`${p.filters ?? 16} → ${Number(p.filters ?? 16) * 4}`, `stride ${p.stride ?? 1}`, 'skip +']
      case 'invertedresidual': return [`${p.filters ?? 32} out`, `×${p.expand ?? 4} wide`, `stride ${p.stride ?? 1}`]
      case 'pad': return [`+${p.size ?? 1} border`, String(p.kind ?? 'zero') === 'reflect' ? 'mirrored' : 'zeros']
      case 'upsample': return [`×${p.scale ?? 2}`, String(p.mode ?? 'bilinear')]
      case 'convtranspose': return [`${p.filters ?? 32} filters`, `${p.kernel ?? 4}×${p.kernel ?? 4}`, `grow ×${p.stride ?? 2}`]
      case 'pixelshuffle': return [`×${p.scale ?? 2} bigger`, 'channels → pixels']
      case 'globalmaxpool': return ['strongest value', '→ 1×1']
      case 'adaptivepool': return [`→ ${p.size ?? 4}×${p.size ?? 4}`, String(p.kind ?? 'avg') === 'max' ? 'strongest' : 'average']
      case 'groupnorm': return [`${p.groups ?? 4} groups`]
      case 'alphadropout': return [`drop ${p.rate ?? 0.2}`, 'pairs with SELU']
      case 'gaussnoise': return [`fuzz ${p.std ?? 0.05}`, 'training only']
      case 'conv2d': return [`${p.filters} filters`, `${p.kernel}×${p.kernel}`, `stride ${p.stride}`, `pad ${p.padding}`, ...(Number(p.groups ?? 1) > 1 ? [`groups ${p.groups}`] : [])]
      case 'activation': return [String(p.kind).replace('_', ' ').toUpperCase()]
      case 'maxpool': return [`${p.size}×${p.size}`, `stride ${p.stride}`]
      case 'avgpool': return [`${p.size}×${p.size} avg`, `stride ${p.stride}`]
      case 'batchnorm': return ['normalize']
      case 'dropout': return [`drop ${p.rate}`]
      case 'dropout2d': return [`drop2d ${p.rate}`]
      case 'flatten': return ['grid → list']
      case 'dense': return [`${p.units} units`]
      case 'start': return ['entry point']
      case 'end': return ['exit point']
      case 'note': return ['annotation']
      default: return []
    }
  }

  const invalidAfterFlatten = useMemo(() => {
    const flat = layers.findIndex((l) => l.type === 'flatten')
    if (flat === -1) return new Set<string>()
    const bad = new Set<string>()
    for (const l of layers.slice(flat + 1)) {
      // Blocks that need a grid of pixels — below a Flatten there is none left.
      const needsAGrid = ['conv2d', 'maxpool', 'avgpool', 'resblock', 'dropout2d', 'gap', 'seblock',
        'globalmaxpool', 'pad', 'upsample', 'convtranspose', 'pixelshuffle', 'adaptivepool',
        'bottleneck', 'invertedresidual', 'spatialattention']
      if (needsAGrid.includes(l.type)) bad.add(l.id)
    }
    return bad
  }, [layers])

  const nodes: Node[] = useMemo(
    () =>
      layers.map((l, i) => ({
        id: l.id,
        type: 'cnn',
        data: {
          invalid: invalidAfterFlatten.has(l.id) ? 'After a Flatten the tensor is 1-D — this layer cannot run here. Move it above the Flatten.' : undefined,
          icon: LAYER_META[l.type].icon,
          label: l.label,
          chips: chipsFor(l),
          inShape: shapeSteps[i]?.inShape === '·' ? undefined : shapeSteps[i]?.inShape,
          outShape: shapeSteps[i]?.outShape === '·' ? undefined : shapeSteps[i]?.outShape,
          color: LAYER_META[l.type].color,
          filters: weightsByIndex.get(i)?.filters,
          trained: weights?.trained,
          selected: selectedId === l.id
        },
        position: { x: 60, y: i * 118 }
      })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [layers, shapeSteps, selectedId, weightsByIndex, weights?.trained, invalidAfterFlatten]
  )

  const edges: Edge[] = useMemo(
    () =>
      layers.slice(1).map((l, i) => ({
        id: `e-${layers[i].id}-${l.id}`,
        source: layers[i].id,
        target: l.id,
        animated: true,
        label: shapeSteps[i]?.outShape !== shapeSteps[i]?.inShape ? shapeSteps[i]?.outShape : undefined,
        labelStyle: { fontFamily: 'ui-monospace, monospace', fontSize: 8.5, fill: '#9A9284' },
        labelBgStyle: { fill: '#FAF6EF', fillOpacity: 0.9 },
        labelBgPadding: [4, 2] as [number, number],
        style: { stroke: '#C9BBA3', strokeWidth: 2 }
      })),
    [layers, shapeSteps]
  )

  const [rfNodes, setRfNodes, onNodesChange] = useNodesState(nodes)
  const [rfEdges, setRfEdges, onEdgesChange] = useEdgesState(edges)

  useEffect(() => {
    setRfNodes((prev) => {
      const pos = new Map(prev.map((n) => [n.id, n.position]))
      return nodes.map((n) => ({ ...n, position: pos.get(n.id) ?? n.position }))
    })
  }, [nodes, setRfNodes])
  useEffect(() => { setRfEdges(edges) }, [edges, setRfEdges])

  const onConnect = useCallback(
    (params: Connection) => setRfEdges((eds) => addEdge(params, eds)),
    [setRfEdges]
  )

  const appendSpecs = (specs: { type: LayerType; label: string; params: Record<string, number | string> }[]) => {
    const nodes: LayerNode[] = specs.map((s) => ({ id: uid(), type: s.type, label: s.label, params: { ...s.params } }))
    setLayers((prev) => [...prev, ...nodes])
    setSelectedId(nodes[nodes.length - 1]?.id ?? null)
    setWeights(null)
    return nodes
  }

  const handleTool = (tool: Tool) => {
    if (tool.kind === 'soon') {
      showToast(`“${tool.label}” is coming soon — deliberately not wired up yet. The Toolbox never fakes a block.`)
      return
    }
    if (tool.kind === 'action') {
      switch (tool.action) {
        case 'gamelab': setView('game'); break
        case 'export_pytorch': openExport('pytorch'); break
        case 'export_keras': openExport('keras'); break
        case 'export_onnx': exportOnnx(); break
        case 'enable_augmentation':
          setSettings((current) => ({ ...current, augment: true }))
          setView('maker')
          showToast(String(settings.dataset).startsWith('custom:') ? 'Image augmentation enabled for the custom dataset.' : 'Augmentation is enabled; select a custom image-folder dataset for it to apply.')
          break
        case 'set_cosine_schedule':
          setSettings((current) => ({ ...current, lrSchedule: 'cosine' }))
          setView('maker')
          showToast('Cosine learning-rate decay selected in the Training panel.')
          break
        case 'show_gradcam': setView('maker'); showToast('Grad-CAM is in the right-hand Training panel; choose an image and a trained model.'); break
        case 'open_lan_training': setView('lan-training'); break
        case 'export_script': exportScript(); break
        case 'export_ddp': exportDdpScript(); break
        case 'export_pipe': exportPipeScript(); break
        case 'save': saveProject(); break
        case 'guide': setView('guide'); break
        case 'combiner': setView('combiner'); break
        case 'layers-editor': setView('layers'); break
        case 'new_project': newProject(); break
        default: showToast('Nothing wired to that action yet')
      }
      return
    }
    if (tool.creates && tool.creates.length > 0) {
      appendSpecs(tool.creates)
      showToast(tool.creates.length > 1 ? `${tool.label} — ${tool.creates.length} blocks added` : `${tool.label} added`)
    }
  }

  const loadStarter = () => {
    const starter = PRESET_MODELS.find((preset) => preset.id === 'starter_cnn')
    setLayers(starter ? starter.layers.map((spec) => ({ id: uid(), type: spec.type, label: spec.label, params: { ...spec.params } })) : [])
    setSettings({ ...defaultSettings, dataset: '' })
    setProjectName('Starter CNN')
    setWeights(null)
    setSelectedId(null)
    setView('maker')
    showToast('Optional starter blocks added — choose a dataset before training')
  }

  const loadPreset = (preset: { name: string; layers: { type: LayerType; label: string; params: Record<string, number | string> }[] }) => {
    setLayers(preset.layers.map((s) => ({ id: uid(), type: s.type, label: s.label, params: { ...s.params } })))
    setProjectName(preset.name)
    setSelectedId(null); setWeights(null); setHistory([]); setLogs([])
    setView('maker')
    showToast(`${preset.name} loaded — press Train when ready`)
  }

  const loadSaved = (m: SavedModel) => {
    setLayers(cloneLayers(m.layers))
    setProjectName(m.name)
    setSelectedId(null); setWeights(null); setHistory([]); setLogs([])
    setView('maker')
    showToast(`Loaded “${m.name}” — press Train when ready`)
  }

  const updateLayer = (id: string, params: Record<string, number | string>) => {
    setLayers((prev) => prev.map((l) => (l.id === id ? { ...l, params } : l)))
    setWeights(null)
  }

  const deleteLayer = (id: string) => {
    setLayers((prev) => prev.filter((l) => l.id !== id))
    setWeights(null)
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
    setWeights(null)
  }

  const selectedLayer = layers.find((l) => l.id === selectedId) || null

  const newProject = () => {
    setLayers([])
    setSettings(defaultSettings)
    setProjectName('Untitled Model')
    setHistory([])
    setLogs([])
    setSelectedId(null)
    setWeights(null)
    localStorage.removeItem(STORAGE_KEY)
    setView('maker')
    showToast('Blank canvas — pick a block from the Toolbox')
  }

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
    log('Training complete!')
  }

  const train = async () => {
    if (!settings.dataset) {
      showToast('Choose or import a dataset in the Train panel first')
      return
    }
    if (!layers.some((l) => !['start', 'end', 'note'].includes(l.type))) {
      showToast('Canvas is blank — add at least one Conv2D or Dense block first')
      log('Nothing to train yet — the canvas has no trainable blocks.')
      return
    }
    setTraining(true)
    setHistory([])
    setTrainMetric('accuracy')
    let sawError = false
    try {
      const res = await fetch(`${API}/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ layers, settings })
      })
      if (!res.ok) throw new Error('Backend error')
      const reader = res.body!.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      const handleLine = (line: string) => {
        if (!line.trim()) return
        try {
          const data = JSON.parse(line)
          if (data.type === 'log') log(data.message)
          if (data.type === 'epoch') {
            setHistory((h) => [...h, data.point])
            if (data.metric === 'mae' || data.point.metric === 'mae') {
              setTrainMetric('mae')
              log(`Epoch ${data.point.epoch} — average error ${data.point.error} on training rows, ${data.point.valLoss} on rows it had not seen (in your column's own units)${data.point.learningRate ? `, LR ${data.point.learningRate}` : ''}`)
            } else {
              log(`Epoch ${data.point.epoch} — loss ${data.point.loss}, acc ${(data.point.accuracy * 100).toFixed(1)}%${data.point.learningRate ? `, LR ${data.point.learningRate}` : ''}`)
            }
          }
          if (data.type === 'done') {
            if (data.metric === 'mae') {
              setTrainMetric('mae')
              log(`Training complete! On rows it had not seen, its answers were off by ${data.meanAbsoluteError} on average — spreadsheet model saved on this PC`)
              log(`Use it now: open 🔎 Use my model and add a new spreadsheet to label.`)
              showToast('Trained ✔ — spreadsheet model saved')
            } else {
              log(`Training complete! Final accuracy ${(data.accuracy * 100).toFixed(1)}% — weights saved on this PC`)
              if (data.table) {
                log(`Spreadsheet model saved for “${data.table.name}” — ${data.table.featureCount} input number(s) per row, ${data.table.task === 'number' ? 'estimating one number' : `${data.table.labels.length} possible answers`}.`)
                log(`Use it now: open 🔎 Use my model and add a new spreadsheet to label.`)
                showToast('Trained ✔ — spreadsheet model saved')
              } else {
                showToast('Trained ✔ — real weights loaded into the canvas')
                loadWeights()
              }
            }
          }
          if (data.type === 'error') {
            sawError = true
            log(`Error: ${data.message}`)
            showToast(`Training failed: ${data.message}`)
          }
        } catch { /* partial line — will be handled by the buffer */ }
      }
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const parts = buffer.split('\n')
        buffer = parts.pop() ?? ''
        for (const line of parts) handleLine(line)
      }
      buffer += decoder.decode()
      if (buffer.trim()) handleLine(buffer)
    } catch (err: any) {
      if (!sawError) {
        log('Backend unreachable — running demo mode (simulated training)')
        await simulateTraining()
      }
    } finally {
      setTraining(false)
    }
  }

  const saveProject = () => {
    const blob = new Blob([JSON.stringify({ name: projectName, layers, settings }, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${projectName.replace(/\s+/g, '_')}.cnnbuddy.json`
    a.click()
    URL.revokeObjectURL(url)
    showToast('Project saved')
  }

  const loadProject = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    file.text().then((text) => {
      try {
        const data = JSON.parse(text)
        const parsed = sanitizeLayers(data.layers)
        if (!parsed) { showToast('Not a valid CNNbuddy project'); return }
        setLayers(parsed)
        if (data.settings && typeof data.settings === 'object') setSettings({ ...defaultSettings, ...data.settings })
        setProjectName(String(data.name ?? 'Loaded Project'))
        setWeights(null)
        showToast('Project loaded')
      } catch {
        showToast('Invalid project file')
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

  const exportCode = async (kind: 'pytorch' | 'keras', mode: 'backend' | 'quick') => {
    const ds = String(settings.dataset).toLowerCase()
    if (ds.startsWith('csv:') && mode === 'quick') {
      showToast('Spreadsheet models export through the local backend — the offline quick exporter covers picture models only.')
      return
    }
    if (mode === 'backend') {
      if (!backendOnline) {
        showToast('Backend export needs the Python backend (start.sh / install.bat). Choose Quick export for the offline subset.')
        return
      }
      try {
        const res = await fetch(`${API}/export`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ layers, kind, dataset: settings.dataset })
        })
        if (!res.ok) {
          let detail = `Backend error ${res.status}`
          try { const err = await res.json(); if (err?.detail) detail = String(err.detail) } catch {}
          showToast(`Export failed: ${detail}`)
          return
        }
        const data = await res.json()
        if (!data?.code || !data?.filename) {
          showToast('Export failed — the backend returned no code. Check its log.')
          return
        }
        download(data.filename, data.code)
        showToast(`Exported ${data.filename} (backend — the reference exporter)`)
      } catch {
        showToast('Export failed — could not reach the backend. Is it still running? Try Quick export.')
      }
      return
    }
    try {
      const code = kind === 'pytorch' ? generatePythonCode(layers, settings.dataset) : generateKerasCode(layers, settings.dataset)
      download(kind === 'pytorch' ? 'model_pytorch.py' : 'model_keras.py', code)
      showToast('Exported via quick export (offline — the backend exporter is the reference)')
    } catch (err: any) {
      showToast(`Can't export: ${err?.message ?? err}`)
    }
  }

  const openExport = (kind: 'pytorch' | 'keras') => {
    if (String(settings.dataset).toLowerCase().startsWith('csv:')) {
      if (kind === 'keras') {
        showToast('Spreadsheet models export as a standalone PyTorch script — Keras does not cover them yet.')
        return
      }
      void exportCode('pytorch', 'backend')
      return
    }
    setExportAsk(kind)
  }

  const exportOnnx = async () => {
    if (String(settings.dataset).toLowerCase().startsWith('csv:')) {
      showToast('CSV projects use an MLP rather than the canvas CNN, so ONNX CNN export is not available for this dataset.')
      return
    }
    if (!backendOnline) {
      showToast('ONNX export needs the local Python backend. Start CNNbuddy and try again.')
      return
    }
    try {
      const res = await fetch(`${API}/export`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ layers, kind: 'onnx', dataset: settings.dataset }),
      })
      if (!res.ok) {
        let detail = `Backend error ${res.status}`
        try { const err = await res.json(); if (err?.detail) detail = String(err.detail) } catch {}
        showToast(`ONNX export failed: ${detail}`)
        return
      }
      const blob = await res.blob()
      if (!blob.size) {
        showToast('ONNX export failed — the backend returned an empty model.')
        return
      }
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = 'cnnbuddy_model.onnx'
      a.click()
      URL.revokeObjectURL(url)
      showToast('Exported checked ONNX model. Inputs must use CNNbuddy dataset normalization; outputs are raw logits.')
    } catch {
      showToast('ONNX export failed — could not reach the backend. Is it still running?')
    }
  }

  const exportPipeScript = () => {
    try {
      const code = generatePipelineTrainingScript(layers, settings)
      download('train_pipe.py', code)
      showToast('Exported train_pipe.py — each node holds part of the model; CNNbuddy_STAGE_LAYERS sizes weak vs strong PCs')
    } catch (err: any) {
      showToast(`Can't export pipeline script: ${err?.message ?? err}`)
    }
  }

  const exportDdpScript = () => {
    try {
      const code = generateDdpTrainingScript(layers, settings)
      download('train_ddp.py', code)
      showToast('Exported train_ddp.py — the header comment has the exact torchrun command per node')
    } catch (err: any) {
      showToast(`Can't export DDP script: ${err?.message ?? err}`)
    }
  }

  const exportScript = () => {
    try {
      const code = generateTrainingScript(layers, settings)
      download('train_model.py', code)
      showToast('Exported train_model.py — run it anywhere torch + torchvision are installed')
    } catch (err: any) {
      showToast(`Can't export training script: ${err?.message ?? err}`)
    }
  }

  const paramsLabel = weights && weights.layers.length > 0 ? `${(weights.params / 1e6) >= 1 ? (weights.params / 1e6).toFixed(2) + 'M' : Math.round(weights.params / 1000) + 'K'} params` : null

  return (
    <div className="app">
      {navOpen && <button type="button" className="nav-scrim" aria-label="Close navigation" onClick={() => setNavOpen(false)} />}

      {/* Sidebar — docked on wide screens, an off-canvas drawer on compact screens */}
      <aside
        id="app-sidebar"
        className={`sidebar ${navOpen ? 'open' : ''}`}
        aria-label="Main navigation"
        onClick={(event) => {
          if ((event.target as HTMLElement).closest('.nav-item, .new-btn')) setNavOpen(false)
        }}
      >
        <div className="brand">
          <div className="logo">🧠</div>
          <div>
            <strong>CNNbuddy</strong>
            <small>Visual CNN Builder</small>
          </div>
          <button type="button" className="sidebar-close" aria-label="Close navigation" onClick={() => setNavOpen(false)}>×</button>
        </div>

        <button className="new-btn" onClick={newProject}>
          + New project
        </button>

        <div className="nav-section">
          <h4>Workspaces</h4>
          <div className={`nav-item ${view === 'mode-select' ? 'active' : ''}`} onClick={() => setView('mode-select')}>⌂ Choose a workspace</div>
          <div className={`nav-item ${view === 'home' || view === 'maker' || view === 'layers' || view === 'combiner' ? 'active' : ''}`} onClick={() => setView('home')}>🧩 Small–Mid Models</div>
          <div className={`nav-item ${view === 'llm' || view === 'agent' || view === 'coding' || view === 'sandbox-browser' ? 'active' : ''}`} onClick={() => setView('llm')}>💬 LLMs &amp; Agents</div>
          <div className={`nav-item small ${view === 'coding' ? 'active' : ''}`} onClick={() => setView('coding')}>🧑‍💻 Local coding workspace</div>
          <div className={`nav-item small ${view === 'sandbox-browser' ? 'active' : ''}`} onClick={() => setView('sandbox-browser')}>🧭 Sandbox browser</div>
        </div>

        <div className="nav-section">
          <h4>Small–Mid Studio</h4>
          <div className={`nav-item ${view === 'home' ? 'active' : ''}`} onClick={() => setView('home')}>⌂ Overview</div>
          <div className={`nav-item ${view === 'maker' ? 'active' : ''}`} onClick={() => setView('maker')}>🎨 CNN Maker</div>
          <div className={`nav-item ${view === 'combiner' ? 'active' : ''}`} onClick={() => setView('combiner')}>🧬 Combiner <span className="new-pill">New</span></div>
          <div className={`nav-item ${view === 'layers' ? 'active' : ''}`} onClick={() => setView('layers')}>🧱 Layers Editor <span className="new-pill">New</span></div>
          <div className={`nav-item ${view === 'predict' ? 'active' : ''}`} onClick={() => setView('predict')} title="Run your trained model over a folder of your own pictures and export a spreadsheet">🔎 Use my model <span className="new-pill">New</span></div>
          <div className={`nav-item ${view === 'agent' ? 'active' : ''}`} onClick={() => setView('agent')}>🤖 My Agent <span className="new-pill">New</span></div>
        </div>

        <div className="nav-section">
          <h4>Play & Learn</h4>
          <div className={`nav-item ${view === 'game' ? 'active' : ''}`} onClick={() => setView('game')}>🎮 Game Lab</div>
          <div className={`nav-item ${view === 'guide' ? 'active' : ''}`} onClick={() => setView('guide')}>📖 Guide</div>
          <div className={`nav-item ${view === 'faq' ? 'active' : ''}`} onClick={() => setView('faq')}>❓ FAQ</div>
          <div className={`nav-item ${view === 'groups' ? 'active' : ''}`} onClick={() => setView('groups')}>👥 Home computer groups <span className="new-pill">New</span></div>
          <div className={`nav-item ${view === 'lan-training' ? 'active' : ''}`} onClick={() => setView('lan-training')}>🖧 Train across computers <span className="new-pill">Beta</span></div>
        </div>

        <div className="nav-section">
          <h4>Projects</h4>
          <div className="nav-item small" title="Your current project autosaves in this browser">{projectName || 'Untitled'}</div>
          <div className="nav-item small" onClick={() => setView('layers')} title="Open your saved models in the Layers Editor">📦 My Models <span className="nav-count">{registryModels.length}</span></div>
          <div className={`nav-item small ${view === 'vault' ? 'active' : ''}`} onClick={() => setView('vault')} title="Encrypted project backups stored only on this PC">🔐 Local encrypted vault {vaultSessionToken && <span className="nav-count">Unlocked</span>}</div>
        </div>

        <div className="sidebar-footer">
          <span className={`badge ${backendOnline ? 'online' : 'offline'}`}>
            {backendOnline ? '● Backend connected' : '○ Demo mode'}
          </span>
          <div style={{ marginTop: 8 }}>Runs on your PC.<br />LAN groups share messages only when you sync.</div>
        </div>
      </aside>

      {/* Main */}
      <div className="main">
        <header className="topbar">
          <button
            type="button"
            className="mobile-nav-btn"
            aria-label="Open navigation"
            aria-controls="app-sidebar"
            aria-expanded={navOpen}
            onClick={() => setNavOpen(true)}
          >☰ <span>Menu</span></button>
          <span className="crumb">{crumbFor[view]}<span className="crumb-sep">›</span></span>
          {view !== 'vault' && view !== 'mode-select' && view !== 'llm' && view !== 'coding' && view !== 'sandbox-browser' && <input
            aria-label="Project name"
            className="project-name"
            value={projectName}
            onChange={(e) => setProjectName(e.target.value)}
            placeholder="Project name"
          />}
          {view !== 'home' && view !== 'mode-select' && view !== 'llm' && view !== 'coding' && view !== 'sandbox-browser' && (
            <div className="top-actions">
              <button onClick={saveProject}>Save</button>
              <label className="btn-label">
                Load
                <input type="file" accept=".json" onChange={loadProject} hidden />
              </label>
              <button onClick={() => openExport('pytorch')}>Export PyTorch</button>
              <button onClick={() => openExport('keras')}>Export Keras</button>
              <button onClick={exportOnnx} disabled={!backendOnline} title="Requires trained weights and the local backend">Export ONNX</button>
              <button onClick={exportScript} title="Runnable training script with your layers and Train-panel settings baked in">Train Script</button>
              <button onClick={exportDdpScript} title="Multi-PC training over your LAN — torchrun + DistributedDataParallel. Honest speeds, data never leaves each node">🌐 DDP Script</button>
              <button onClick={exportPipeScript} title="The model itself split across PCs — each node auto-benchmarks and gets a slice sized for its hardware (weak PCs fewer layers; override via CNNbuddy_STAGE_LAYERS). For models too big for one PC; slower than DDP">🧩 Pipe Script</button>
            </div>
          )}
        </header>

        {view === 'mode-select' && (
          <ModeSelect
            onChooseSmallMid={() => setView('home')}
            onChooseLlm={() => setView('llm')}
          />
        )}

        {view === 'llm' && (
          <LlmWorkspace
            onOpenAgent={() => setView('agent')}
            onOpenCoding={() => setView('coding')}
            onOpenBrowser={() => setView('sandbox-browser')}
            onBack={() => setView('mode-select')}
          />
        )}

        {view === 'coding' && <CodingWorkspace onBack={() => setView('llm')} />}
        {view === 'sandbox-browser' && <SandboxBrowserWorkspace onBack={() => setView('llm')} />}

        {view === 'home' && (
          <HomeView
            projectName={projectName}
            layers={layers}
            settings={settings}
            registry={registryModels}
            trained={weights ? weights.trained : null}
            onNewModel={newProject}
            onOpenMaker={() => setView('maker')}
            onOpenCombiner={() => setView('combiner')}
            onOpenLayersEditor={() => setView('layers')}
            onOpenGameLab={() => setView('game')}
            onOpenAgent={() => setView('agent')}
            onLoadPreset={loadPreset}
            onLoadSaved={loadSaved}
          />
        )}

        {view === 'layers' && (
          <LayersEditor
            layers={layers}
            settings={settings}
            selectedId={selectedId}
            registry={registryModels}
            onLayersChange={(ls) => { setLayers(ls); setWeights(null) }}
            onLoadModel={(ls, name) => { setLayers(ls); setProjectName(name); setWeights(null); setSelectedId(null); setHistory([]); setLogs([]); setView('maker'); showToast(`Loaded “${name}” — press Train when ready`) }}
            onEditInMaker={(id) => { if (id) setSelectedId(id); setView('maker') }}
            onRegistryChanged={reloadRegistry}
            onNotify={showToast}
          />
        )}

        {view === 'combiner' && (
          <CombinerView
            settings={settings}
            registry={registryModels}
            onBuild={(ls, name) => { setLayers(ls); setProjectName(name); setWeights(null); setSelectedId(null); setHistory([]); setLogs([]); setView('maker'); showToast(`“${name}” sent to the Maker — press Train`) }}
            onSaveToRegistry={(name, ls) => { saveToRegistry(name, ls, settings.dataset) }}
            onRegistryChanged={reloadRegistry}
            onNotify={showToast}
          />
        )}

        {view === 'maker' && (
          <div className="layout">
            <nav className="maker-section-nav" aria-label="CNN Maker sections">
              <button type="button" aria-controls="maker-canvas" onClick={() => scrollMakerTo('maker-canvas')}>🎨 Canvas</button>
              <button type="button" aria-controls="maker-toolbox" onClick={() => scrollMakerTo('maker-toolbox')}>🧰 Toolbox</button>
              <button type="button" aria-controls="maker-inspector" onClick={() => scrollMakerTo('maker-inspector')}>⚙️ Properties &amp; training</button>
            </nav>

            <aside id="maker-toolbox" className="left">
              <ToolPalette onTool={handleTool} />
              <div className="panel model-summary">
                <h3>The CNN <span style={{ fontWeight: 400, color: 'var(--ink-3)' }}>· {layers.length} layers</span></h3>
                <ol>
                  {layers.map((l, i) => (
                    <li key={l.id} onClick={() => setSelectedId(l.id)} className={selectedId === l.id ? 'active' : ''}>
                      <span>{LAYER_META[l.type].icon} {l.label}</span>
                      <span className="shape">{shapeSteps[i]?.outShape}</span>
                    </li>
                  ))}
                </ol>
                <div className="tip" style={{ marginTop: 10 }}>
                  <strong>This is your network.</strong> Top to bottom — images enter at the top, the answer comes out at the bottom.
                </div>
              </div>
            </aside>

            <main id="maker-canvas" className="canvas-wrap">
              <div className="canvas-header">
                <span className="canvas-header-left">
                  <span className="canvas-scroll-hint">Scroll for more sections · drag canvas to move · use +/− to zoom</span>
                  {paramsLabel && <span className="params-pill">⬡ {paramsLabel}</span>}
                  {training
                    ? <span className="untrained-badge">training in progress…</span>
                    : weights && (weights.trained
                      ? <span className="trained-badge">trained weights</span>
                      : <span className="untrained-badge">untrained</span>)}
                </span>
                <span className="canvas-header-right">
                  <button className="weights-btn ghost" onClick={undoLayers} disabled={!canUndo} title="Undo (Ctrl/Cmd+Z)" aria-label="Undo">↶</button>
                  <button className="weights-btn ghost" onClick={redoLayers} disabled={!canRedo} title="Redo (Ctrl/Cmd+Shift+Z)" aria-label="Redo">↷</button>
                  <button className="weights-btn" onClick={() => loadWeights()} disabled={!backendOnline || weightsLoading}>
                    {weightsLoading ? '⏳ Loading…' : '↻ Weights'}
                  </button>
                  <a
                    className={`weights-btn ${weights?.trained ? '' : 'disabled'}`}
                    href="/api/model.pt"
                    download="cnnbuddy_model.pt"
                    title={weights?.trained ? 'Download the trained weights (PyTorch .pt)' : 'Train a model first — the .pt download unlocks after a real training run'}
                    onClick={(e) => { if (!weights?.trained) { e.preventDefault(); showToast('Train a model first — then the .pt download works.') } }}
                  >⬇ .pt</a>
                  <button className="reset-link" onClick={loadStarter} title="Optional: insert a starter architecture. No model or dataset is selected by default.">⇪ Insert optional starter CNN</button>
                </span>
              </div>
              <div className="canvas-body">
                {layers.length === 0 && (
                  <div className="canvas-empty">
                    <div className="canvas-empty-icon">🟢</div>
                    <h2>Blank canvas</h2>
                    <p>The way n8n starts with nothing on the board — here too.<br />Add a <strong>Start</strong> marker, a <strong>🔍 Conv2D</strong>, or a whole <strong>🧱 block</strong> from the Toolbox.</p>
                    <div className="canvas-empty-ctas">
                      <button className="home-cta primary" onClick={loadStarter}>⇪ Insert optional starter CNN</button>
                      <button className="home-cta" onClick={() => setView('combiner')}>🧬 Build from the Combiner</button>
                    </div>
                  </div>
                )}
                <ReactFlow
                  nodes={rfNodes}
                  edges={rfEdges}
                  nodeTypes={nodeTypes}
                  onNodesChange={onNodesChange}
                  onEdgesChange={onEdgesChange}
                  onConnect={onConnect}
                  onNodeClick={(_, node) => setSelectedId(node.id)}
                  fitView
                  fitViewOptions={FIT_VIEW_OPTIONS}
                  minZoom={0.15}
                  zoomOnScroll={!compactLayout}
                  preventScrolling={!compactLayout}
                >
                  <Background color="#E8E0D0" gap={20} />
                  <Controls />
                </ReactFlow>
              </div>
            </main>

            <aside id="maker-inspector" className="right">
              <PropertiesPanel layer={selectedLayer} onUpdate={updateLayer} onDelete={deleteLayer} onMove={moveLayer} />
              <TrainingPanel
                layers={layers}
                settings={settings}
                onChange={setSettings}
                training={training}
                onTrain={train}
                backendOnline={backendOnline}
                datasets={datasets}
                onDatasetsChanged={refreshDatasets}
                onNotify={showToast}
              />
              <ResultsChart data={history} logs={logs} metric={trainMetric} />
              <GradCamPanel layers={layers} dataset={settings.dataset} backendOnline={backendOnline} />
            </aside>
          </div>
        )}

        {view === 'predict' && (
          <UseMyModel
            layers={layers}
            settings={settings}
            backendOnline={backendOnline}
            onNotify={showToast}
          />
        )}

        {view === 'agent' && (
          <AgentStudio
            projectName={projectName}
            layers={layers}
            settings={settings}
            backendOnline={backendOnline}
            onNotify={showToast}
          />
        )}

        {view === 'game' && <GameLab backendOnline={backendOnline} onNotify={showToast} />}
        {view === 'groups' && <LanGroups />}
        {view === 'lan-training' && <LanTraining layers={layers} settings={settings} backendOnline={backendOnline} onModelImported={importLanModel} />}
        {view === 'vault' && <LocalVault
          backendOnline={backendOnline}
          currentProject={{ projectName, layers, settings }}
          sessionToken={vaultSessionToken}
          username={vaultUsername}
          onSessionChange={handleVaultSessionChange}
          onLoadProject={loadVaultProject}
          onNotify={showToast}
        />}

        {view === 'guide' && (
          <div className="view-scroll">
            <GuideView guide={guide} about={about} />
          </div>
        )}

        {view === 'faq' && (
          <div className="view-scroll">
            <FaqView items={faq} />
          </div>
        )}
      </div>

      {paletteOpen && (
        <CommandPalette
          onClose={() => setPaletteOpen(false)}
          onTool={(tool) => { handleTool(tool); setPaletteOpen(false) }}
          onNavigate={(v) => setView(v)}
          onExport={(kind) => { setView('maker'); kind === 'script' ? exportScript() : kind === 'ddp' ? exportDdpScript() : kind === 'pipe' ? exportPipeScript() : openExport(kind) }}
          onSave={saveProject}
          onTrain={() => { setView('maker'); train() }}
          onNewProject={newProject}
        />
      )}


      {exportAsk && (
        <div className="export-overlay" role="dialog" aria-modal="true" aria-label="Choose export mode" onClick={() => setExportAsk(null)}>
          <div className="export-card" onClick={(e) => e.stopPropagation()}>
            <h3>Export {exportAsk === 'pytorch' ? 'PyTorch' : 'Keras'} — pick a path</h3>
            <p className="hint" style={{ marginTop: 2 }}>Both produce a runnable <code>.py</code> — pick per situation.</p>
            <div className="export-options">
              <button className="export-option" disabled={!backendOnline} onClick={() => { const k = exportAsk; setExportAsk(null); exportCode(k, 'backend') }}>
                <span className="export-option-title">🔧 Backend export <em>(reference)</em></span>
                <span className="export-option-sub">{backendOnline ? 'Handles everything, including Residual Blocks — uses your local backend.' : 'Needs the Python backend running (start.sh / install.bat).'}</span>
              </button>
              <button className="export-option" onClick={() => { const k = exportAsk; setExportAsk(null); exportCode(k, 'quick') }}>
                <span className="export-option-title">⚡ Quick export <em>(offline)</em></span>
                <span className="export-option-sub">Instant, no backend needed. Plain Sequential subset — Residual Blocks are refused, not faked.</span>
              </button>
            </div>
            <button className="export-cancel" onClick={() => setExportAsk(null)}>Cancel</button>
          </div>
        </div>
      )}

      {/* ⌘K hint for discoverability */}
      <button className="cmdk-hint-btn" onClick={() => setPaletteOpen(true)} title="Command palette">⌘K</button>

      {toast && <div className="toast" role="status" aria-live="polite">{toast}</div>}
    </div>
  )
}
