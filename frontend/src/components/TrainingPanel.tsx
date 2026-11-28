import { TrainSettings } from '../lib/types'

interface Props {
  settings: TrainSettings
  onChange: (s: TrainSettings) => void
  training: boolean
  onTrain: () => void
  backendOnline: boolean
}

export default function TrainingPanel({ settings, onChange, training, onTrain, backendOnline }: Props) {
  const set = (k: keyof TrainSettings, v: string | number) => onChange({ ...settings, [k]: v })

  return (
    <div className="panel">
      <h3>📊 Dataset & Training</h3>

      <label>Dataset (built-in, one click)
        <select value={settings.dataset} onChange={(e) => set('dataset', e.target.value)}>
          <option value="mnist">MNIST — handwritten digits (0-9)</option>
          <option value="fashion">Fashion-MNIST — clothes</option>
          <option value="cifar10">CIFAR-10 — animals & vehicles</option>
        </select>
      </label>

      <div className="grid2">
        <label>Epochs
          <input type="number" value={settings.epochs} onChange={(e) => set('epochs', Number(e.target.value))} />
          <small>Times to go through data</small>
        </label>
        <label>Batch size
          <input type="number" value={settings.batchSize} onChange={(e) => set('batchSize', Number(e.target.value))} />
          <small>Images at once</small>
        </label>
        <label>Learning rate
          <input type="number" step="0.0001" value={settings.learningRate} onChange={(e) => set('learningRate', Number(e.target.value))} />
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
        {training ? '⏳ Training...' : '▶ Train Model'}
      </button>

      <p className="hint" style={{ marginTop: 8 }}>
        {backendOnline ? '✅ Python backend connected — real training' : '⚠️ Backend offline — demo mode (simulated training). Start backend for real PyTorch training.'}
      </p>
    </div>
  )
}
