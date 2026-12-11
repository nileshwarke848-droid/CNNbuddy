import { useCallback, useEffect, useRef, useState } from 'react'
import { LayerNode, TrainSettings } from '../lib/types'

interface ImportedModel {
  sessionId: string
  dataset: string
  layers: Array<{ type: string; label: string; params: Record<string, number | string> }>
  settings: Pick<TrainSettings, 'epochs' | 'batchSize' | 'learningRate' | 'optimizer'>
  metrics: { accuracy: number; valAccuracy: number }
  torchVersion: string
  estimatedParameters: number
  modelSpec: { inputChannels: number; inputSize: number; numClasses: number }
  preprocessing: string
  backupCreated?: boolean
}

type ImportMode = 'replace' | 'match'

interface Props {
  layers: LayerNode[]
  settings: TrainSettings
  backendOnline: boolean
  onModelImported: (model: ImportedModel, mode: ImportMode) => Promise<void>
}

const SUPPORTED_DATASETS = new Set(['mnist', 'fashion', 'cifar10'])
const phaseNames: Record<string, string> = {
  waiting: 'Waiting for approval',
  'waiting-owner': 'Waiting for the coordinator',
  approved: 'Approved and ready',
  starting: 'Connecting computers…',
  running: 'Training now',
  completed: 'Finished',
  failed: 'Stopped with a problem',
  cancelled: 'Cancelled',
  declined: 'Declined',
}

export default function LanTraining({ layers, settings, backendOnline, onModelImported }: Props) {
  const [status, setStatus] = useState<any>(null)
  const [coordinatorUrl, setCoordinatorUrl] = useState('')
  const [worldSize, setWorldSize] = useState(2)
  const [groupId, setGroupId] = useState('')
  const [inviteCode, setInviteCode] = useState('')
  const [joinCode, setJoinCode] = useState('')
  const [modelFile, setModelFile] = useState<File | null>(null)
  const [modelPreview, setModelPreview] = useState<ImportedModel | null>(null)
  const [importMode, setImportMode] = useState<ImportMode>('replace')
  const modelFileRef = useRef<HTMLInputElement>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const refresh = useCallback(async () => {
    if (!backendOnline) return
    try {
      const response = await fetch('/api/lan-training/status')
      const data = await response.json().catch(() => ({}))
      if (!response.ok) {
        if (response.status === 403) { setStatus({ enabled: false }); return }
        throw new Error(data.detail || 'Could not check LAN training.')
      }
      setStatus(data)
      setCoordinatorUrl((current) => current || (data.localAddress ? `http://${data.localAddress}:8000` : ''))
      if (data.ownerSession?.inviteCode) setInviteCode(data.ownerSession.inviteCode)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not check LAN training.')
    }
  }, [backendOnline])

  useEffect(() => { void refresh() }, [refresh])
  useEffect(() => {
    if (!backendOnline || !status?.enabled) return
    const timer = window.setInterval(() => { void refresh() }, 2500)
    return () => window.clearInterval(timer)
  }, [backendOnline, status?.enabled, refresh])

  const post = async (url: string, body?: unknown) => {
    const response = await fetch(url, {
      method: 'POST',
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    })
    const data = await response.json().catch(() => ({}))
    if (!response.ok) throw new Error(data.detail || 'That action did not work. Try again.')
    return data
  }

  const run = async (action: () => Promise<void>) => {
    setBusy(true); setError(''); setNotice('')
    try { await action(); await refresh() }
    catch (e) { setError(e instanceof Error ? e.message : 'Something went wrong.') }
    finally { setBusy(false) }
  }

  const createSession = () => run(async () => {
    if (!window.confirm(`Start a ${worldSize}-computer CPU training session for ${settings.dataset}, ${settings.epochs} epoch(s)? Other computers must approve too. PyTorch's training traffic is not encrypted, so use only a trusted private network.`)) return
    const result = await post('/api/lan-training/sessions', {
      coordinatorUrl,
      worldSize,
      groupId: groupId.trim(),
      job: {
        layers: layers.filter((layer) => !['start', 'end', 'note'].includes(layer.type)),
        dataset: settings.dataset,
        epochs: settings.epochs,
        batchSize: settings.batchSize,
        learningRate: settings.learningRate,
        optimizer: settings.optimizer,
      },
    })
    setInviteCode(result.inviteCode || '')
    setNotice('Session made. Share the invite privately; each computer must also approve before training can start.')
  })

  const joinSession = () => run(async () => {
    const joined = await post('/api/lan-training/join', { inviteCode: joinCode })
    setJoinCode('')
    setNotice(`Request sent to the coordinator for ${joined.dataset}. Wait for its approval, then approve on this computer too.`)
  })

  const validateModelFile = () => run(async () => {
    if (!modelFile) return
    if (modelFile.size > 64 * 1024 * 1024) throw new Error('Choose a model bundle no larger than 64 MB.')
    const form = new FormData()
    form.append('file', modelFile)
    const response = await fetch('/api/models/inspect-lan', { method: 'POST', body: form })
    const data = await response.json().catch(() => ({}))
    if (!response.ok) throw new Error(data.detail || 'CNNbuddy could not validate this model bundle.')
    setModelPreview(data as ImportedModel)
    setNotice('Bundle validated. Review its dataset and architecture below, then choose how to import it.')
  })

  const importModel = () => run(async () => {
    if (!modelFile || !modelPreview) return
    const summary = `${modelPreview.dataset}, ${modelPreview.layers.length} layers, ${Number(modelPreview.estimatedParameters).toLocaleString()} parameters, validation accuracy ${Math.round(modelPreview.metrics.valAccuracy * 100)}%`
    const action = importMode === 'replace'
      ? `Adopt this model (${summary})? CNNbuddy will replace the current canvas architecture, project settings, and local trained weights. A backup of existing weights will be kept.`
      : `Import this model (${summary}) into the current project? Its dataset and CNN must match; only local trained weights will be replaced. A backup of existing weights will be kept.`
    if (!window.confirm(action)) return
    const form = new FormData()
    form.append('file', modelFile)
    form.append('mode', importMode)
    if (importMode === 'match') {
      form.append('currentDataset', settings.dataset)
      form.append('currentLayers', JSON.stringify(layers.filter((layer) => !['start', 'end', 'note'].includes(layer.type))))
    }
    const response = await fetch('/api/models/import-lan', { method: 'POST', body: form })
    const data = await response.json().catch(() => ({}))
    if (!response.ok) throw new Error(data.detail || 'CNNbuddy could not import this model bundle.')
    await onModelImported(data as ImportedModel, importMode)
    setModelFile(null); setModelPreview(null)
    if (modelFileRef.current) modelFileRef.current.value = ''
    setNotice(`Model imported from ${data.dataset}. Validation accuracy: ${Math.round((data.metrics?.valAccuracy || 0) * 100)}%.${data.backupCreated ? ' Previous local weights were saved as model.pt.previous.' : ''}`)
  })

  const workerConsent = (allow: boolean) => run(async () => {
    if (allow && !window.confirm('Approve this training on this computer? It will use your CPU and built-in dataset. The coordinator can start only after you approve and the owner approves you.')) return
    await post('/api/lan-training/consent', { allow })
    setNotice(allow ? 'Your approval was sent. The coordinator still needs to approve this computer.' : 'Your decline or withdrawal was sent to the coordinator; this computer will not start training.')
  })

  const approvePeer = (peerId: string) => run(async () => {
    if (!window.confirm(`Approve computer ${peerId.slice(0, 12)}… for this session? It will train the shown CNN on its own built-in dataset after you start.`)) return
    await post('/api/lan-training/sessions/approve', { peerId })
    setNotice('Approval sent. The other person must also approve on their computer.')
  })

  const startSession = () => run(async () => {
    if (!window.confirm('Start the shared training now? It uses CPU on every approved computer. Stop it from this screen if something looks wrong.')) return
    await post('/api/lan-training/sessions/start')
    setNotice('Training started on the approved computers.')
  })

  const cancelSession = () => run(async () => {
    if (!window.confirm('Cancel this shared training session on all connected computers?')) return
    await post('/api/lan-training/sessions/cancel')
    setNotice('Cancel request sent to the session computers.')
  })

  const leaveSession = () => run(async () => {
    if (!window.confirm('Stop this computer’s part of the shared training? The coordinator will cancel the session on all computers.')) return
    await post('/api/lan-training/sessions/leave')
    setNotice('This computer left the run and notified the coordinator.')
  })

  const clearSession = () => run(async () => {
    await post('/api/lan-training/sessions/clear')
    setInviteCode('')
    setNotice('Finished session dismissed. You can now create or join another session.')
  })

  const copyInvite = async () => {
    try { await navigator.clipboard.writeText(inviteCode); setNotice('Invite copied. Share it privately with trusted computers only.') }
    catch { setNotice('Select and copy the invite code. It contains a private session key; never post it publicly.') }
  }

  const enabled = Boolean(status?.enabled)
  const owner = status?.ownerSession
  const worker = status?.workerSession
  const supportedDataset = SUPPORTED_DATASETS.has(settings.dataset)
  const torchAvailable = Boolean(status?.torchAvailable)
  const activeParticipants = (owner?.participants || []).filter((peer: any) => peer.phase !== 'declined')
  const participantsReady = owner && activeParticipants.length === owner.worldSize - 1
    && activeParticipants.every((peer: any) => peer.ready)

  return (
    <div className="view-scroll">
      <div className="view-inner lan-training">
        <div className="view-hero">
          <h1>Train together on your home network <span className="pro-badge">LAN</span></h1>
          <p>CNNbuddy can coordinate a small, approved training session across 2–5 of your own computers. This first version uses CPU and built-in image datasets.</p>
        </div>

        <section className="lan-training-warning panel">
          <strong>Read this before turning it on</strong>
          <p>Every computer must opt in and a person at each computer must approve the same session. CNNbuddy sends the model settings—not your images. Each computer gets its own copy of the built-in dataset; the first run may download it and use disk space. PyTorch then sends model updates over your network, and <b>that training traffic is not encrypted</b>. Use only a trusted private home/office network, not public Wi-Fi. There is no guaranteed speed-up; network traffic can make training slower.</p>
        </section>

        {!backendOnline && <section className="panel"><h2>Start CNNbuddy's local engine</h2><p>The Python backend must be running before LAN training can be used.</p></section>}

        {backendOnline && !enabled && <section className="panel lan-training-enable">
          <h2>Turn on this optional feature</h2>
          <p>It starts off. On every computer, restart CNNbuddy with this setting:</p>
          <label>Mac or Linux</label><pre>CNNBUDDY_LAN_TRAINING=1 ./start.sh</pre>
          <label>Windows Command Prompt</label><pre>set CNNBUDDY_LAN_TRAINING=1 &amp;&amp; start.bat</pre>
          <p className="hint">Allow CNNbuddy on your private network only. TCP port 8000 carries approvals; port 29500 is used for training. Firewalls may also ask to allow Python. Do not open these ports to the public internet.</p>
        </section>}

        {enabled && <div className="lan-training-columns">
          <div className="lan-training-left">
            <section className="panel">
              <h2>Coordinate a session</h2>
              <p className="hint">This computer becomes the coordinator. Other people paste your invite code and approve before training starts.</p>
              {!owner && <>
                <label>Your private-network address (port 8000)
                  <input value={coordinatorUrl} onChange={(event) => setCoordinatorUrl(event.target.value)} placeholder="http://192.168.1.20:8000" />
                </label>
                <small className="lan-training-hint">CNNbuddy guessed: {status?.localAddress ? `http://${status.localAddress}:8000` : 'no private address found — enter one from your network settings'}</small>
                <label>How many computers? (including this one)
                  <select value={worldSize} onChange={(event) => setWorldSize(Number(event.target.value))}>
                    {[2, 3, 4, 5].map((count) => <option key={count} value={count}>{count} computers</option>)}
                  </select>
                </label>
                <label>Record checkpoints in a group chain? (optional group id)
                  <input value={groupId} onChange={(event) => setGroupId(event.target.value)}
                         maxLength={64} placeholder="paste a group id — empty trains without the chain" />
                </label>
                <small className="lan-training-hint">With a group id, every finished session posts its weights hash and held-out accuracy as a signed checkpoint in that group's tamper-proof chain (created on first use); another computer must spot-check each round before the next can build. The id is signed into the invite, so every joining computer sees the same target.</small>
                <p className="hint">The current CNN layers and training settings are shared. Only MNIST, Fashion-MNIST, and CIFAR-10 are supported in this first version.</p>
                {!supportedDataset && <p className="lan-training-inline-error">Choose MNIST, Fashion-MNIST, or CIFAR-10 in the CNN Maker first.</p>}
                {!torchAvailable && <p className="lan-training-inline-error">PyTorch was not found by this backend. Install the backend requirements and restart CNNbuddy before coordinating training.</p>}
                <button className="home-cta primary" disabled={busy || !torchAvailable || !coordinatorUrl.trim() || !layers.length || !supportedDataset} onClick={createSession}>Create training invite</button>
              </>}
              {owner && <>
                <div className="lan-training-summary"><strong>{owner.dataset}</strong><span>{owner.worldSize} computers · {owner.epochs} epochs · batch {owner.batchSize} · {owner.optimizer} · learning rate {owner.learningRate}</span><span>About {Number(owner.parameters).toLocaleString()} parameters · PyTorch {status?.torchVersion}</span><span>Status: {phaseNames[owner.phase] || owner.phase}</span></div>
                <div className="lan-training-layer-list"><strong>Shared CNN architecture</strong>{(owner.layers || []).map((layer: any, index: number) => <span key={`${layer.type}-${index}`}>{index + 1}. {layer.label || layer.type}{layer.params && Object.keys(layer.params).length ? ` — ${Object.entries(layer.params).map(([key, value]) => `${key} ${value}`).join(', ')}` : ''}</span>)}</div>
                <label>Private invite code (share privately)
                  <textarea value={inviteCode || owner.inviteCode || ''} readOnly rows={4} onFocus={(event) => event.currentTarget.select()} />
                </label>
                <button className="home-cta" disabled={!inviteCode && !owner.inviteCode} onClick={copyInvite}>Copy private invite</button>
                <small className="lan-training-hint">The invite contains the model setup and a temporary secret key. Share it only with computers you trust.</small>
                <div className="lan-training-peers">
                  <h3>Other computers</h3>
                  {(owner.participants || []).length === 0 ? <p className="hint">Waiting for computers to request access with this invite.</p> : owner.participants.map((peer: any) => (
                    <div className="lan-training-peer" key={peer.peerId}>
                      <div><strong>Computer {peer.peerId.slice(0, 12)}…</strong><small>{peer.address} · PyTorch {peer.torchVersion}</small><small>{peer.phase === 'declined' ? 'They declined this session.' : peer.ready ? 'Both people approved.' : peer.workerApproved ? 'They approved; your approval is still needed.' : 'Waiting for this computer’s local approval.'}</small>{peer.progress && <small>Epoch {peer.progress.epoch}: validation accuracy {Math.round((peer.progress.valAccuracy || 0) * 100)}%</small>}</div>
                      {!peer.ownerApproved && owner.phase === 'waiting' && peer.phase !== 'declined' && <button className="home-cta" disabled={busy || !peer.workerApproved} onClick={() => approvePeer(peer.peerId)}>Approve</button>}
                    </div>
                  ))}
                </div>
                {owner.phase === 'waiting' && <button className="home-cta primary" disabled={busy || !participantsReady} onClick={startSession}>Start shared training</button>}
                {['starting', 'running'].includes(owner.phase) && <button className="home-cta danger" disabled={busy} onClick={cancelSession}>Cancel training</button>}
                {owner.phase === 'completed' && owner.modelReady && <a className="home-cta primary lan-training-download" href={`/api/lan-training/sessions/${owner.id}/model`} download>Download trained model</a>}
                {owner.groupId && <div className="lan-training-summary"><strong>⛓ Group chain</strong><span>{owner.groupId.slice(0, 14)}… — finished sessions post signed checkpoints here; someone else must spot-check each round (measure the weights on their computer) before the next can build.</span></div>}
                {owner.bridge && <p className="hint">✅ Checkpoint round {owner.bridge.round} posted to the chain{owner.bridge.created ? ' (run created)' : ''} — awaiting another computer's spot-check.</p>}
                {owner.bridgeError && <p className="lan-training-inline-error">Chain not updated: {owner.bridgeError}</p>}
                {['completed', 'failed', 'cancelled', 'declined'].includes(owner.phase) && <button className="home-cta" disabled={busy} onClick={clearSession}>Dismiss finished session</button>}
                {owner.progress && <div className="lan-training-progress"><strong>Epoch {owner.progress.epoch} / {owner.epochs}</strong><span>Validation accuracy: {Math.round((owner.progress.valAccuracy || 0) * 100)}%</span><span>Training loss: {owner.progress.loss}</span></div>}
              </>}
            </section>

            {owner?.logs?.length > 0 && <section className="panel lan-training-log"><h3>Session messages</h3><pre>{owner.logs.slice(-8).join('\n')}</pre></section>}
          </div>

          <div className="lan-training-right">
            <section className="panel">
              <h2>Join a session</h2>
              {!worker ? <>
                <p className="hint">Paste the private invite code from the computer coordinating training. You will see the settings and choose whether to approve.</p>
                <textarea value={joinCode} onChange={(event) => setJoinCode(event.target.value)} rows={4} placeholder="Paste the complete invite code" aria-label="Training invite code" />
                {!torchAvailable && <p className="lan-training-inline-error">PyTorch was not found by this backend. Install the backend requirements before joining a training run.</p>}
                <button className="home-cta" disabled={busy || !torchAvailable || !joinCode.trim()} onClick={joinSession}>Request to join</button>
              </> : <>
                <div className="lan-training-summary"><strong>{worker.dataset}</strong><span>{worker.worldSize} computers · {worker.epochs} epochs · batch {worker.batchSize} · {worker.optimizer} · learning rate {worker.learningRate}</span><span>About {Number(worker.parameters).toLocaleString()} parameters · PyTorch {status?.torchVersion}</span><span>Status: {phaseNames[worker.phase] || worker.phase}</span></div>
                <div className="lan-training-layer-list"><strong>Model you are being asked to train</strong>{(worker.layers || []).map((layer: any, index: number) => <span key={`${layer.type}-${index}`}>{index + 1}. {layer.label || layer.type}{layer.params && Object.keys(layer.params).length ? ` — ${Object.entries(layer.params).map(([key, value]) => `${key} ${value}`).join(', ')}` : ''}</span>)}</div>
                <p className="hint">Your computer will use CPU and its local copy of the built-in dataset (first use may download it). It sends model updates over the private network; those updates are not encrypted.</p>
                {['waiting', 'waiting-owner', 'approved'].includes(worker.phase) && <div className="lan-training-consent">{worker.phase === 'waiting' && <button className="home-cta primary" disabled={busy} onClick={() => workerConsent(true)}>Approve this session</button>}<button className="home-cta" disabled={busy} onClick={() => workerConsent(false)}>{worker.phase === 'waiting' ? 'Decline' : 'Withdraw approval'}</button></div>}
                {worker.phase === 'waiting-owner' && <p className="lan-training-hint">You approved. The coordinator still needs to approve this computer.</p>}
                {worker.phase === 'approved' && <p className="lan-training-hint">You and the coordinator approved. Training starts when the coordinator presses Start.</p>}
                {['starting', 'running'].includes(worker.phase) && <button className="home-cta danger" disabled={busy} onClick={leaveSession}>Stop training on this computer</button>}
                {worker.progress && <div className="lan-training-progress"><strong>Epoch {worker.progress.epoch} / {worker.epochs}</strong><span>Validation accuracy: {Math.round((worker.progress.valAccuracy || 0) * 100)}%</span></div>}
                {worker.logs?.length > 0 && <div className="lan-training-log"><pre>{worker.logs.slice(-8).join('\n')}</pre></div>}
                {['completed', 'failed', 'cancelled', 'declined'].includes(worker.phase) && <button className="home-cta" disabled={busy} onClick={clearSession}>Dismiss finished session</button>}
              </>}
            </section>
          </div>
        </div>}

        {backendOnline && <section className="panel lan-model-import">
          <h2>Use a downloaded LAN model in CNNbuddy</h2>
          <p className="hint">Choose a new CNNbuddy LAN bundle (.pt). CNNbuddy checks the embedded dataset, architecture, and every tensor shape before replacing local weights. Arbitrary PyTorch checkpoints and older raw state-dict downloads are not accepted.</p>
          <label htmlFor="lan-model-file">Model bundle (.pt or .pth, up to 64 MB)</label>
          <input ref={modelFileRef} id="lan-model-file" type="file" accept=".pt,.pth,application/octet-stream" onChange={(event) => { setModelFile(event.target.files?.[0] || null); setModelPreview(null) }} />
          {modelFile && <small className="lan-training-hint">Selected: {modelFile.name} · {(modelFile.size / (1024 * 1024)).toFixed(1)} MB</small>}
          {!modelPreview && <button className="home-cta" disabled={busy || !modelFile} onClick={validateModelFile}>{busy ? 'Validating bundle…' : 'Validate and preview bundle'}</button>}
          {modelPreview && <>
            <div className="lan-training-summary"><strong>Validated: {modelPreview.dataset}</strong><span>{modelPreview.layers.length} layers · {Number(modelPreview.estimatedParameters).toLocaleString()} parameters · input {modelPreview.modelSpec.inputSize}×{modelPreview.modelSpec.inputSize}×{modelPreview.modelSpec.inputChannels} · {modelPreview.modelSpec.numClasses} classes</span><span>{modelPreview.settings.epochs} epochs · batch {modelPreview.settings.batchSize} · {modelPreview.settings.optimizer} · PyTorch {modelPreview.torchVersion}</span><span>Validation accuracy: {Math.round(modelPreview.metrics.valAccuracy * 100)}%</span></div>
            <div className="lan-training-layer-list"><strong>Architecture in this file</strong>{modelPreview.layers.map((layer, index) => <span key={`${layer.type}-${index}`}>{index + 1}. {layer.label || layer.type}{Object.keys(layer.params || {}).length ? ` — ${Object.entries(layer.params).map(([key, value]) => `${key} ${value}`).join(', ')}` : ''}</span>)}</div>
            <label className="lan-model-mode"><input type="radio" name="lan-model-import-mode" checked={importMode === 'replace'} onChange={() => setImportMode('replace')} /> Adopt the bundle’s CNN architecture and dataset settings</label>
            <label className="lan-model-mode"><input type="radio" name="lan-model-import-mode" checked={importMode === 'match'} onChange={() => setImportMode('match')} /> Keep my current project; import only if its dataset and CNN exactly match</label>
            {importMode === 'match' && <small className="lan-training-hint">Labels may differ; the dataset, layer order, layer types, and parameters must match. CNNbuddy checks again during import.</small>}
            <button className="home-cta primary" disabled={busy || !modelFile} onClick={importModel}>{busy ? 'Rechecking and importing…' : 'Import validated model'}</button>
          </>}
          <small className="lan-training-hint">Import replaces the local weights used by the CNN Maker and resume training. If local weights already exist, CNNbuddy keeps a backup named <code>model.pt.previous</code>. The model stays on this computer.</small>
        </section>}

        {(error || notice) && <div className={`lan-training-notice ${error ? 'error' : ''}`} role={error ? 'alert' : 'status'}>{error || notice}</div>}
        {owner?.error && <div className="lan-training-notice error" role="alert">{owner.error}</div>}
        {worker?.error && <div className="lan-training-notice error" role="alert">{worker.error}</div>}
      </div>
    </div>
  )
}
