import { GuideData, FALLBACK_ABOUT } from '../lib/content'

export default function GuideView({ guide, about }: { guide: GuideData; about: typeof FALLBACK_ABOUT }) {
  return (
    <div className="view-inner">
      <div className="view-hero">
        <h1>Guide</h1>
        <p>From zero to a trained neural network — the whole path, in plain words.</p>
      </div>

      <h2 className="view-h2">1 · Your six steps to a trained model</h2>
      <div className="steps">
        {guide.steps.map((s) => (
          <div key={s.n} className="step-card">
            <div className="step-n">{s.n}</div>
            <div>
              <div className="step-title">{s.title}</div>
              <p className="step-body">{s.body}</p>
            </div>
          </div>
        ))}
      </div>

      <h2 className="view-h2">2 · What each layer does (in one sentence)</h2>
      <div className="layer-grid">
        {guide.layers.map((l) => (
          <div key={l.name} className="layer-card">
            <div className="layer-icon">{l.icon}</div>
            <div className="layer-name">{l.name}</div>
            <p className="layer-plain">{l.plain}</p>
            <p className="layer-tip"><strong>Tip:</strong> {l.tip}</p>
          </div>
        ))}
      </div>

      {guide.predict && guide.predict.length > 0 && (
        <>
          <h2 className="view-h2">3 · Use my model — put your trained model to work</h2>
          <div className="layer-grid">
            {guide.predict.map((item, i) => (
              <div key={i} className="layer-card">
                <div className="layer-icon">{item.icon}</div>
                <div className="layer-name">{item.title}</div>
                <p className="layer-plain">{item.body}</p>
              </div>
            ))}
          </div>
        </>
      )}

      {guide.gamelab && guide.gamelab.length > 0 && (
        <>
          <h2 className="view-h2">4 · The Game Lab — a CNN that learns by playing</h2>
          <div className="layer-grid">
            {guide.gamelab.map((g, i) => (
              <div key={i} className="layer-card">
                <div className="layer-icon">{g.icon}</div>
                <div className="layer-name">{g.title}</div>
                <p className="layer-plain">{g.body}</p>
              </div>
            ))}
          </div>
        </>
      )}

      {guide.agent && guide.agent.length > 0 && (
        <>
          <h2 className="view-h2">5 · My Agent: answer from your documents</h2>
          <div className="layer-grid">
            {guide.agent.map((item, i) => (
              <div key={i} className="layer-card">
                <div className="layer-icon">{item.icon}</div>
                <div className="layer-name">{item.title}</div>
                <p className="layer-plain">{item.body}</p>
              </div>
            ))}
          </div>
        </>
      )}

      {guide.groups && guide.groups.length > 0 && (
        <>
          <h2 className="view-h2">6 · Home computer groups: message safety and sync</h2>
          <div className="layer-grid">
            {guide.groups.map((item, i) => (
              <div key={i} className="layer-card">
                <div className="layer-icon">{item.icon}</div>
                <div className="layer-name">{item.title}</div>
                <p className="layer-plain">{item.body}</p>
              </div>
            ))}
          </div>
        </>
      )}

      {guide.hardware && guide.hardware.length > 0 && (
        <>
          <h2 className="view-h2">7 · What your hardware can build (the honest answers)</h2>
          <div className="layer-grid">
            {guide.hardware.map((h, i) => (
              <div key={i} className="layer-card">
                <div className="layer-icon">{h.icon}</div>
                <div className="layer-name">{h.title}</div>
                <p className="layer-plain">{h.body}</p>
              </div>
            ))}
          </div>
        </>
      )}


      <h2 className="view-h2">8 · When training goes wrong</h2>
      <div className="trouble-grid">
        {guide.troubleshooting.map((t, i) => (
          <div key={i} className="trouble-card">
            <div className="trouble-problem">⚠ {t.problem}</div>
            <div className="trouble-fix">{t.fix}</div>
          </div>
        ))}
      </div>

      <div className="about-card">
        <div className="about-logo">🧠</div>
        <div>
          <div className="about-title">{about.name} <span className="about-version">v{about.version}</span></div>
          <p className="about-tagline">{about.tagline}</p>
          <div className="about-stack">{about.stack.map((s) => <span key={s} className="about-pill">{s}</span>)}</div>
          <p className="about-license">{about.license} license · local-first · optional network sharing happens only when you choose it</p>
        </div>
      </div>
    </div>
  )
}
