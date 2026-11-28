import { useState } from 'react'
import { FaqItem } from '../lib/content'

export default function FaqView({ items }: { items: FaqItem[] }) {
  const [open, setOpen] = useState<number>(0)
  return (
    <div className="view-inner">
      <div className="view-hero">
        <h1>FAQ</h1>
        <p>Everything people usually ask — answered in plain words.</p>
      </div>
      <div className="faq-list">
        {items.map((item, i) => (
          <div key={i} className={`faq-item ${open === i ? 'open' : ''}`} data-open={open === i}>
            <button className="faq-q" aria-expanded={open === i} onClick={() => setOpen(open === i ? -1 : i)}>
              <span>{item.q}</span>
              <span className="faq-chev">{open === i ? '−' : '+'}</span>
            </button>
            {open === i && <div className="faq-a">{item.a}</div>}
          </div>
        ))}
      </div>
      <p className="view-foot">Still stuck? The backend console prints the exact error — most issues are a missing dependency or port 8000 already in use.</p>
    </div>
  )
}
