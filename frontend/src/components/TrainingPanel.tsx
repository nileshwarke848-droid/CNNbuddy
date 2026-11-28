import { TrainSettings } from '../lib/types'
import CustomDatasets, { CustomDataset } from './CustomDatasets'

interface Props {
  settings: TrainSettings
  onChange: (s: TrainSettings) => void
  training: boolean
  onTrain: () => void
  backendOnline: boolean
  datasets: CustomDataset[]
  onDatasetsChanged: () => Promise<void>
  onNotify: (msg: string) => void
}

export default function TrainingPanel({ settings, onChange, training, onTrain, backendOnline, datasets, onDatasetsChanged, onNotify }: Props) {
  const set = (k: keyof TrainSettings, v: string | number) => onChange({ ...settings, [k]: v })

  const selectDataset = (id: string) => set('dataset', id)

  const handleUploaded = async (id: string) => {
    await onDatasetsChanged()
    set('dataset', id)
    onNotify('Dataset uploaded ✔')
  }

  const handleDelete = async (kind: string, name: string) => {
    if (!window.confirm(`Delete dataset "${name}"? This cannot be undone.`)) return
    await fetch(`/api/datasets/${kind}/${encodeURIComponent(name)}`, { method: 'DELETE' })
    await onDatasetsChanged()
    if (settings.dataset === `${kind}:${name}`) set('dataset', 'mnist')
    onNotify('Dataset deleted')
  }

  const builtin = [
    { id: 'mnist', name: 'MNIST — handwritten digits (0-9)' },
    { id: 'fashion', name: 'Fashion-MNIST — clothes' },
    { id: 'cifar10', name: 'CIFAR-10 — animals & vehicles' },
  ]
  const custom = datasets.filter((d) => d.kind !== 'builtin')

  return (
    <div className="panel">
      <h3>📊 Dataset & Training</h3>

      <label>Dataset
        <select value={settings.dataset} onChange={(e) => set('dataset', e.target.value)}>
          <optgroup label="Built-in (one click)">
            {builtin.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </optgroup>
          {custom.length > 0 && (
            <optgroup label="My datasets">
              {custom.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </optgroup>
          )}
        </select>
      </label>

      <CustomDatasets
        datasets={datasets}
        selected={settings.dataset}
        onSelect={selectDataset}
        onUploaded={handleUploaded}
        onDelete={handleDelete}
        backendOnline={backendOnline}
      />

      <div className="grid2">
        <label>Epochs
          <input type="number" min={1} value={settings.epochs} onChange={(e) => set('epochs', Number(e.target.value))} />
          <small>Times to go through data</small>
        </label>
        <label>Batch size
          <input type="number" min={1} value={settings.batchSize} onChange={(e) => set('batchSize', Number(e.target.value))} />
          <small>Images at once</small>
        </label>
        <label>Learning rate
          <input type="number" step="0.0001" min={0} value={settings.learningRate} onChange={(e) => set('learningRate', Number(e.target.value))} />
          <small>How fast it learns</small>
        </label>
        <label>Optimizer
          <select value={settings.optimizer} onChange={(e) => set('optimizer', e.target.value)}>
            <option value="adam">Adam (recommended)</option>
            <option value="sgd">SGD</option>
          </select>
        </label>
      </div>

      <button className="train-btn" onClick={onTrain} disabled={training}>
        {training ? '⏳ Training…' : '▶ Train Model'}
      </button>

      <p className="hint" style={{ marginTop: 8 }}>
        {backendOnline ? '✅ Python backend connected — real training on this PC' : '⚠️ Backend offline — demo mode (simulated training). Start: cd backend && python main.py'}
      </p>
    </div>
  )
}
