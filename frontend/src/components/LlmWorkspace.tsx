interface Props {
  onOpenAgent: () => void
  onBack: () => void
}

export default function LlmWorkspace({ onOpenAgent, onBack }: Props) {
  return (
    <div className="view-scroll mode-select-page">
      <section className="mode-select-hero llm-hero">
        <button className="mode-back" onClick={onBack}>← Choose a different workspace</button>
        <span className="mode-kicker">LLMs &amp; Agents</span>
        <h1>Choose how to work with a language model</h1>
        <p>A language model is an AI that works mainly with text. One path is available now; the other needs more building first.</p>
      </section>

      <div className="llm-path-list">
        <article className="llm-path-card available">
          <div className="llm-path-title">
            <span className="mode-card-icon" aria-hidden="true">🤖</span>
            <div><span className="mode-card-status ready">Available now</span><h2>Use an existing model</h2></div>
          </div>
          <p>Build an assistant with a personality and optional tools. My Agent can connect to a supported AI provider or a local model through Ollama. Check provider privacy and settings before sending anything private.</p>
          <button className="home-cta primary" onClick={onOpenAgent}>Open My Agent →</button>
        </article>

        <article className="llm-path-card future">
          <div className="llm-path-title">
            <span className="mode-card-icon" aria-hidden="true">🛠️</span>
            <div><span className="mode-card-status planned">Future goal</span><h2>Train a model from the beginning</h2></div>
          </div>
          <p>This means teaching a new language model from a large collection of examples, rather than connecting to one that already exists. It is not built yet. CNNbuddy should begin with small educational experiments and clearly explain the data, time, and computer power needed.</p>
          <div className="llm-reality-note"><strong>Not a promise to make a ChatGPT-sized model.</strong> Building a leading general-purpose model requires enormous computing resources, high-quality data, specialist work, and rigorous testing. A big member count by itself does not guarantee that result.</div>
        </article>
      </div>

      <aside className="mode-note">
        <strong>Shared-computer work is a separate future challenge</strong>
        <p>The current computer-group tools work only on a trusted local network. A future volunteer-computing project needs real-world tests for network speed, computer availability, privacy, and whether the combined work is actually useful.</p>
      </aside>
    </div>
  )
}
