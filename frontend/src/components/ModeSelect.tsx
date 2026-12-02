interface Props {
  onChooseSmallMid: () => void
  onChooseLlm: () => void
}

export default function ModeSelect({ onChooseSmallMid, onChooseLlm }: Props) {
  return (
    <div className="view-scroll mode-select-page">
      <section className="mode-select-hero">
        <span className="mode-kicker">Your AI workshop</span>
        <h1>What would you like to make?</h1>
        <p>Choose the kind of work you want to do. The app should first learn your goal, then guide you to suitable examples and a matching model—not pretend one model can do every job.</p>
      </section>

      <div className="mode-cards">
        <button className="mode-card mode-card-ready" onClick={onChooseSmallMid}>
          <span className="mode-card-icon" aria-hidden="true">🧩</span>
          <span className="mode-card-status ready">Ready to explore</span>
          <h2>Small–Mid Models</h2>
          <p>Start with picture recognition today. Next, CNNbuddy should guide you to different model types for table predictions, text, audio, and picture creation. Those new trainers are planned—not available yet.</p>
          <span className="mode-card-tags"><span>Picture recognition · available</span><span>Tables · planned</span><span>Text &amp; audio · planned</span><span>Picture creation · planned</span></span>
          <span className="mode-card-action">Open this workspace <span aria-hidden="true">→</span></span>
        </button>

        <button className="mode-card mode-card-llm" onClick={onChooseLlm}>
          <span className="mode-card-icon" aria-hidden="true">💬</span>
          <span className="mode-card-status mixed">Some tools available</span>
          <h2>LLMs &amp; Agents</h2>
          <p>Use an existing language model to create an assistant. Training a language model from the beginning is a future learning goal, not available yet.</p>
          <span className="mode-card-tags"><span>Existing models · available</span><span>From-scratch training · planned</span></span>
          <span className="mode-card-action">Explore LLMs &amp; Agents <span aria-hidden="true">→</span></span>
        </button>
      </div>

      <aside className="mode-note">
        <strong>A helpful note</strong>
        <p>“Any kind of AI” takes different tools for different jobs. CNNbuddy will add support step by step and show what is ready, what is experimental, and what is still a plan.</p>
      </aside>
    </div>
  )
}
