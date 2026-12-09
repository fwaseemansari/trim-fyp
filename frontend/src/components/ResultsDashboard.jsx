import { useEffect, useRef, useState } from 'react'
import data from '../data/results.json'

const fmt = n => n.toLocaleString('en-US')
const sign = v => (v > 0 ? '+' : '') + v.toFixed(3)

// Diverging bars: one row per setting, change vs. the no-compression baseline.
function DeltaBars({ rows, baseN }) {
  const max = Math.max(...rows.map(r => Math.abs(r.delta)))
  return rows.map(r => {
    const w = (Math.abs(r.delta) / max) * 50
    const pos = r.delta > 0
    const color = r.muted ? 'var(--ink-dim)' : pos ? 'var(--accent)' : 'var(--accent-2)'
    const partial = baseN && r.n < baseN * 0.9
    return (
      <div key={r.label} style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 7, fontSize: '.82rem' }}
        title={`95% CI ${sign(r.ci_lo)} to ${sign(r.ci_hi)}, n = ${fmt(r.n)}`}>
        <div style={{ width: 150, flexShrink: 0, textAlign: 'right' }}>{r.label}</div>
        <div style={{ flex: 1, display: 'flex', alignItems: 'center', height: 18, position: 'relative', background: 'var(--line)', borderRadius: 6 }}>
          <div style={{ position: 'absolute', left: '50%', top: 0, bottom: 0, width: 1, background: 'var(--ink-dim)', opacity: 0.4 }} />
          <div style={{
            position: 'absolute', height: '100%', borderRadius: 6, width: `${w}%`,
            left: pos ? '50%' : `${50 - w}%`, background: color, opacity: r.muted ? 0.55 : 1,
          }} />
        </div>
        <div style={{ width: 54, fontWeight: 700, color }}>{sign(r.delta)}</div>
        <div style={{ width: 100, color: 'var(--ink-dim)' }}>-{r.token_reduction}% tokens</div>
        <div style={{ width: 90, color: partial ? 'var(--accent-2)' : 'var(--ink-dim)', fontSize: '.74rem' }}>
          n={fmt(r.n)}{partial ? ' partial' : ''}
        </div>
      </div>
    )
  })
}

const Heading = ({ children }) => (
  <div style={{ fontSize: '.9rem', color: 'var(--ink-dim)', marginBottom: 10, fontWeight: 600 }}>{children}</div>
)
const Note = ({ children }) => (
  <p style={{ fontSize: '.82rem', color: 'var(--ink-dim)', marginTop: 10 }}>{children}</p>
)

export default function ResultsDashboard() {
  const [animate, setAnimate] = useState(false)
  const [backend, setBackend] = useState('groq')
  const ref = useRef(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const obs = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) { setAnimate(true); obs.disconnect() }
    }, { threshold: 0.3 })
    obs.observe(el)
    return () => obs.disconnect()
  }, [])

  const backendName = backend === 'groq' ? 'Groq gpt-oss-20b' : 'OpenAI'
  const squad = data.squad[backend]
  const cnn = data.cnn_e2e[backend]
  const locomo = data.locomo[backend]

  const squadRows = [...squad.rows].sort((a, b) => b.delta - a.delta).map(r => ({
    label: `${r.name} (${r.level})`, delta: r.delta, ci_lo: r.ci_lo, ci_hi: r.ci_hi,
    token_reduction: r.token_reduction, n: r.n, muted: r.p_adj >= 0.05,
  }))
  const cnnRows = cnn.rows.map(r => ({
    label: `${r.name} (${r.level})`, delta: r.delta, ci_lo: r.ci_lo, ci_hi: r.ci_hi,
    token_reduction: r.token_reduction, n: r.n,
  }))

  const stage = data.cnn_encoder
  const stageFull = stage.find(s => s.name === 'Full text')
  const stageBars = stage.filter(s => s.level === 0.5 && s.name !== 'Full text')
    .sort((a, b) => b.rougeL_recall - a.rougeL_recall)

  const lmFull = locomo.find(l => l.strategy === 'Full history')
  const lmRel = locomo.find(l => l.strategy === 'Relevance-aware')
  const lmSlide = locomo.find(l => l.strategy === 'Sliding window')
  const lmMax = Math.max(...locomo.map(l => l.f1)) * 1.08
  const ce05 = squad.rows.find(r => r.name === 'Cross-encoder' && r.level === 0.5)
  const sigCE = squad.rows.filter(r => r.name === 'Cross-encoder').every(r => r.p_adj >= 0.05)
  const maxCEloss = Math.max(...squad.rows.filter(r => r.name === 'Cross-encoder').map(r => -r.delta))

  return (
    <section id="results">
      <div className="wrap">
        <div className="eyebrow">Evidence</div>
        <h2>What the benchmarks actually show</h2>
        <p style={{ color: 'var(--ink-dim)', maxWidth: 700 }}>
          Built from the CSVs in <code>evaluation/results/</code>: SQuAD v2 ({fmt(squad.baseline.n)} questions),
          CNN/DailyMail ({fmt(cnn.baseline.n)} articles) and LoCoMo ({fmt(lmFull.n)} questions). Every setting
          is compared with the no-compression run on the same samples.
        </p>
        <div className="tabs">
          <button className={`tab ${backend === 'groq' ? 'active' : ''}`} onClick={() => setBackend('groq')}>Groq</button>
          <button className={`tab ${backend === 'openai' ? 'active' : ''}`} onClick={() => setBackend('openai')}>OpenAI</button>
        </div>

        <div style={{ marginTop: 28 }}>
          <Heading>SQuAD v2 ({backendName}): F1 change vs. no compression (baseline F1 {squad.baseline.f1.toFixed(3)}, EM {squad.baseline.em.toFixed(3)})</Heading>
          <DeltaBars rows={squadRows} baseN={squad.baseline.n} />
          <Note>
            Grey bars are not significant after multiple-comparison correction.{' '}
            {sigCE
              ? `The cross-encoder loses at most ${maxCEloss.toFixed(3)} F1 at every level, with no significant drop.`
              : 'See the hover text for each interval.'}{' '}
            Token reduction is measured on the context passage only, not the question or instruction.
          </Note>
        </div>

        <div style={{ marginTop: 44 }} ref={ref}>
          <Heading>CNN/DailyMail, compression stage only: ROUGE-L recall retained at 50% budget ({fmt(stageFull.n)} articles)</Heading>
          {stageBars.map((b, i) => (
            <div className="bar-row" key={b.name}>
              <div className="bar-label">{b.name}</div>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: animate ? `${(b.rougeL_recall / stageFull.rougeL_recall) * 100}%` : '0%', transitionDelay: `${i * 90}ms` }}>
                  {animate ? b.rougeL_recall.toFixed(3) : ''}
                </div>
              </div>
            </div>
          ))}
          <Note>Bars are scaled against the full, uncompressed article ({stageFull.rougeL_recall.toFixed(3)}). No LLM is involved at this stage.</Note>
        </div>

        <div style={{ marginTop: 44 }}>
          <Heading>CNN/DailyMail ({backendName}), end to end: ROUGE-L F1 change vs. no compression (baseline {cnn.baseline.rougeL.toFixed(3)})</Heading>
          <DeltaBars rows={cnnRows} baseN={cnn.baseline.n} />
          <Note>
            Lead-N scores above the uncompressed baseline; every relevance-scored method scores below it.
            Differences are small (about 0.01 to 0.04 ROUGE-L F1). With this many articles even small gaps
            are statistically significant, so read the size of the bar, not only the p-value. CNN/DailyMail's
            compression query is generic, so the scorers have no article-specific signal, unlike SQuAD where the
            query is the real question. Rows marked "partial" finished only part of the articles.
          </Note>
        </div>

        <div style={{ marginTop: 44 }}>
          <Heading>LoCoMo ({backendName}): answer F1 by context strategy ({fmt(lmFull.n)} questions)</Heading>
          {locomo.map((b, i) => (
            <div className="bar-row" key={b.strategy}>
              <div className="bar-label" style={{ width: 130 }}>{b.strategy}</div>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: animate ? `${(b.f1 / lmMax) * 100}%` : '0%', transitionDelay: `${i * 90}ms` }}>
                  {animate ? b.f1.toFixed(3) : ''}
                </div>
              </div>
              <div style={{ width: 90, color: 'var(--ink-dim)', fontSize: '.8rem' }}>{fmt(b.tokens)} tok</div>
            </div>
          ))}
          <Note>
            Tokens are the average per question (prompt plus answer). The full history scores best but costs
            about {fmt(lmFull.tokens)} tokens per question. Relevance-aware selection keeps {lmRel.f1.toFixed(3)} F1
            with about {Math.round((1 - lmRel.tokens / lmFull.tokens) * 100)}% fewer tokens, so it gives up some
            accuracy. Sliding window is cheapest but usually loses the fact being asked about ({lmSlide.f1.toFixed(3)} F1).
          </Note>
        </div>

        <div className="grid3" style={{ marginTop: 40 }}>
          <div className="card">
            <div className="num">SQuAD v2</div>
            <h3>QA</h3>
            <p>Cross-encoder 0.5: {ce05.token_reduction}% fewer context tokens, F1 {sign(ce05.delta)} vs. baseline ({fmt(ce05.n)} questions).<span className="badge">done</span></p>
          </div>
          <div className="card">
            <div className="num">CNN/DailyMail</div>
            <h3>Summarization</h3>
            <p>End-to-end on {fmt(cnn.baseline.n)} articles; the encoder stage covers all {fmt(stageFull.n)}.<span className="badge">done</span></p>
          </div>
          <div className="card">
            <div className="num">LoCoMo</div>
            <h3>Context manager</h3>
            <p>Relevance-aware F1 {lmRel.f1.toFixed(3)} vs. {lmSlide.f1.toFixed(3)} for sliding window; full history {lmFull.f1.toFixed(3)} ({fmt(lmFull.n)} questions).<span className="badge">done</span></p>
          </div>
        </div>
        <p className="note" style={{ marginTop: 18 }}>Data generated {data.generated} by <code>scripts/build_dashboard_data.py</code>.</p>
      </div>
    </section>
  )
}