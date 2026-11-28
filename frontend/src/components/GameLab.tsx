import { useCallback, useEffect, useRef, useState } from 'react'
import { AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts'

interface DesktopStatus {
  enabled: boolean
  ready: boolean
  display: boolean
  mss: boolean
  pyautogui: boolean
  reasons: string[]
}

interface EnvInfo {
  id: string
  name: string
  kind: string
  input: string
  actions: string[]
  desc: string
}

interface GameStatus {
  running: boolean
  episode: number
  targetEpisodes: number
  epsilon: number
  avgReward: number
  bestAvg: number
  totalSteps: number
  recent: { episode: number; reward: number }[]
  frame: string | null
  modelSaved: boolean
  message: string
}

interface Props {
  backendOnline: boolean
  onNotify: (msg: string) => void
}

export default function GameLab({ backendOnline, onNotify }: Props) {
  const [envs, setEnvs] = useState<EnvInfo[]>([])
  const [desktop, setDesktop] = useState<DesktopStatus | null>(null)
  const [status, setStatus] = useState<GameStatus | null>(null)
  const [episodes, setEpisodes] = useState(150)
  const [lr, setLr] = useState(0.001)
  const timer = useRef<number | null>(null)

  const poll = useCallback(async () => {
    try {
      const res = await fetch('/api/game/status')
      if (!res.ok) return
      setStatus(await res.json())
    } catch { /* backend hiccup */ }
  }, [])

  useEffect(() => {
    if (!backendOnline) return
    fetch('/api/game/envs').then(r => r.ok ? r.json() : null).then(d => {
      if (d) { setEnvs(d.envs || []); setDesktop(d.desktop?.status || null) }
    }).catch(() => {})
    poll()
    timer.current = window.setInterval(() => { if (!document.hidden) poll() }, 600)
    return () => { if (timer.current) window.clearInterval(timer.current) }
  }, [backendOnline, poll])

  const start = async () => {
    try {
      const res = await fetch('/api/game/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ episodes, learningRate: lr })
      })
      const data = await res.json()
      if (!data.ok) onNotify(data.message || 'Already running')
      else onNotify('Training started — watch it learn 🎮')
      poll()
    } catch {
      onNotify('Could not start — is the backend running?')
    }
  }

  const stop = async () => {
    await fetch('/api/game/stop', { method: 'POST' })
    onNotify('Stopping after this episode…')
    poll()
  }

  const exportCode = async (fmt: 'keras' | 'pytorch') => {
    const res = await fetch(`/api/game/export/${fmt}`)
    const data = await res.json()
    const blob = new Blob([data.code], { type: 'text/plain' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = data.filename
    a.click()
    URL.revokeObjectURL(a.href)
    onNotify(`Exported ${data.filename}`)
  }

  const downloadPolicy = () => {
    const a = document.createElement('a')
    a.href = '/api/game/model.pt'
    a.download = 'cnnbuddy_policy.pt'
    a.click()
  }

  const running = status?.running ?? false
  const recent = status?.recent ?? []
  const progress = status && status.targetEpisodes > 0 ? Math.min(100, (status.episode / status.targetEpisodes) * 100) : 0

  return (
    <div className="view-scroll">
      <div className="view-inner">
        <div className="view-hero">
          <h1>Game Lab <span className="pro-badge">NEW</span></h1>
          <p>Give the CNN eyes and hands — it learns to play a game from pixels alone, by trial and reward. Progress saves locally, so it keeps improving while you sleep.</p>
        </div>

        {!backendOnline && (
          <div className="game-offline">⚠️ Backend offline — start it with <code>cd backend &amp;&amp; python main.py</code> to use the Game Lab.</div>
        )}

        <div className="game-grid">
          {/* Left column: environment + controls */}
          <div>
            <h2 className="view-h2">1 · Pick an environment</h2>
            {envs.map(env => (
              <div key={env.id} className="env-card active">
                <div className="env-card-head">
                  <span className="env-icon">🌟</span>
                  <div>
                    <div className="env-name">{env.name} <span className="env-builtin">built-in</span></div>
                    <p className="env-desc">{env.desc}</p>
                    <div className="env-meta">Input: {env.input}</div>
                    <div className="env-meta">Actions: {env.actions.join(' ')}</div>
                  </div>
                </div>
              </div>
            ))}

            <div className="env-card disabled">
              <div className="env-card-head">
                <span className="env-icon">🖥️</span>
                <div>
                  <div className="env-name">Desktop app / game <span className="env-beta">experimental</span></div>
                  <p className="env-desc">CNNbuddy would watch a real window and press its keys — off by default for your safety.</p>
                  {desktop ? (
                    desktop.ready ? (
                      <p className="env-ok">✔ Ready — set CNNbuddy_ALLOW_DESKTOP=1 and restart.</p>
                    ) : (
                      <p className="env-warn">Off on this machine: {desktop.reasons.join('; ')}</p>
                    )
                  ) : <p className="env-warn">Status unavailable — backend offline.</p>}
                </div>
              </div>
            </div>

            <h2 className="view-h2">2 · How hard should it train?</h2>
            <div className="game-config panel">
              <label>Episodes per session
                <input type="range" min={10} max={1000} step={10} value={episodes} onChange={e => setEpisodes(Number(e.target.value))} />
                <small>{episodes} episodes ≈ {Math.ceil(episodes * 0.8 / 60)} min on CPU · overnight runs: set 1000+ and leave it on</small>
              </label>
              <label>Learning rate
                <select value={lr} onChange={e => setLr(Number(e.target.value))}>
                  <option value={0.003}>0.003 — fast, noisy</option>
                  <option value={0.001}>0.001 — recommended</option>
                  <option value={0.0003}>0.0003 — slow, steady</option>
                </select>
              </label>
              <button className={`game-toggle ${running ? 'stop' : ''}`} onClick={running ? stop : start} disabled={!backendOnline}>
                {running ? '⏹ Stop training' : '▶ Start training'}
              </button>
            </div>

            <h2 className="view-h2">3 · Export the trained player</h2>
            <div className="game-config panel">
              <p className="hint" style={{ marginBottom: 10 }}>Export works any time — but it only gets good after you see the reward curve climb (usually 100+ episodes on Star Catcher).</p>
              <div className="game-exports">
                <button className="ds-btn" onClick={() => exportCode('keras')}>📤 Keras / TensorFlow .py</button>
                <button className="ds-btn" onClick={() => exportCode('pytorch')}>📤 PyTorch .py</button>
                <button className="ds-btn" onClick={downloadPolicy}>💾 Weights .pt</button>
              </div>
              <p className="ds-hint">Use Keras .py as a template for full TensorFlow — the policy loads straight into a Keras Sequential with the same architecture.</p>
            </div>
          </div>

          {/* Right column: live view + chart */}
          <div>
            <h2 className="view-h2">Live from the game</h2>
            <div className="panel frame-panel">
              <div className="frame-box">
                {status?.frame ? (
                  <img className="frame-img" src={`data:image/png;base64,${status.frame}`} alt="Star Catcher — what the CNN sees" />
                ) : (
                  <div className="frame-empty">Press start — the star falls,<br />the CNN learns to catch it.</div>
                )}
              </div>
              <div className="frame-caption">What the CNN sees (each pixel is a number, nothing else)</div>

              <div className="progress-track"><div className="progress-fill" style={{ width: `${progress}%` }} /></div>
              <div className="game-status-line">{status?.message || 'Idle — press Start to begin training.'}</div>

              <div className="stat-grid">
                <div className="stat-tile"><div className="stat-n">{status?.episode ?? 0}<span className="stat-dim">/{status?.targetEpisodes ?? episodes}</span></div><div className="stat-l">episode</div></div>
                <div className="stat-tile"><div className="stat-n">{(status?.avgReward ?? 0).toFixed(2)}</div><div className="stat-l">avg reward (20)</div></div>
                <div className="stat-tile"><div className="stat-n">{(status?.bestAvg ?? 0).toFixed(2)}</div><div className="stat-l">best avg</div></div>
                <div className="stat-tile"><div className="stat-n">{Math.round((status?.totalSteps ?? 0) / 1000)}k</div><div className="stat-l">frames seen</div></div>
              </div>
              <div className="eps-line">exploration ε = {(status?.epsilon ?? 1).toFixed(2)} <small>(starts at 1.0 = random play, decays as it learns)</small></div>
            </div>

            <h2 className="view-h2">Reward per episode</h2>
            <div className="panel">
              {recent.length > 1 ? (
                <div style={{ height: 180 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={recent}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E8E0D0" />
                      <XAxis dataKey="episode" stroke="#9A9284" tick={{ fontSize: 10 }} />
                      <YAxis stroke="#9A9284" tick={{ fontSize: 11 }} domain={[-12, 12]} />
                      <Tooltip contentStyle={{ background: '#fff', border: '1px solid #E8E0D0', borderRadius: 12, fontSize: 12 }} />
                      <Area type="monotone" dataKey="reward" stroke="#5FA8A0" fill="#5FA8A033" strokeWidth={2} name="Reward" />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="hint">The curve will appear here once episodes start finishing. Catching = +1.0, missing = −1.0, so climbing from negative toward green means it's learning.</p>
              )}
              <p className="ds-hint" style={{ marginTop: 8 }}>💾 Checkpoints save to <code>backend/data/rl/</code> automatically — quit and reopen, training resumes from where it stopped.</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
