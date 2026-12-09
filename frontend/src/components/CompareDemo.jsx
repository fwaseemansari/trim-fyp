import { useState } from 'react'
import { api } from '../api'

const QA_TEXT = `Dustin Ellerman, a Texas shooter, wrapped raw bacon in foil around an M16 and fired rounds to cook it. The process, filmed on his YouTube channel, gained nearly 300,000 views as the gun's heat turned the bacon crisp. After the sizzling shoot, he unveiled the cooked bacon and joked about killing more pigs to the laughter of his friends. Firearms experts noted the stunt was unusual even by viral video standards. Local gun ranges said they had not seen a similar request before.`

const SEED_TURNS = [
  { speaker: 'User', text: 'What is the capital of Paraguay?' },
  { speaker: 'Assistant', text: 'Asunción is the capital of Paraguay.' },
  { speaker: 'User', text: 'What is the weather like there in July?' },
  { speaker: 'Assistant', text: 'July is winter there, mild and dry, around 15-20°C.' },
  { speaker: 'User', text: 'Tell me about its history with dictatorships.' },
  { speaker: 'Assistant', text: 'Paraguay had a long dictatorship under Alfredo Stroessner from 1954 to 1989.' },
]

const TASKS = [
  { id: 'qa', label: 'Q&A' },
  { id: 'summarization', label: 'Summarization' },
  { id: 'conversation', label: 'Conversation' },
]

function Column({ title, data, trim }) {
  return (
    <div className={`panel compare-col ${trim ? 'trim' : ''}`}>
      <h3>{title}</h3>
      <div className="answer-box">{data.answer}</div>
      <div className="stat-row">
        <div className="stat neutral">{data.input_tokens} input tokens</div>
        <div className="stat neutral">{data.output_tokens} output tokens</div>
        <div className="stat neutral">${data.cost_usd.toFixed(6)}</div>
        <div className="stat neutral">{Math.round(data.latency_ms)} ms</div>
      </div>
      <details className="ctx-details">
        <summary>Context sent to the LLM</summary>
        <div className="output">{data.context}</div>
      </details>
    </div>
  )
}

export default function CompareDemo() {
  const [task, setTask] = useState('qa')
  const [text, setText] = useState(QA_TEXT)
  const [query, setQuery] = useState('How many views did the video get?')
  const [turns, setTurns] = useState(SEED_TURNS)
  const [convQuery, setConvQuery] = useState('Who ruled Paraguay for decades?')
  const [scorer, setScorer] = useState('cross_encoder')
  const [level, setLevel] = useState(50)
  const [strategy, setStrategy] = useState('relevance_aware')
  const [maxTokens, setMaxTokens] = useState(60)
  const [maxTurns, setMaxTurns] = useState(3)
  const [compressConv, setCompressConv] = useState(false)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  function switchTask(id) {
    setTask(id)
    setResult(null)
    setError(null)
  }

  function updateTurn(i, field, val) {
    const next = [...turns]
    next[i] = { ...next[i], [field]: val }
    setTurns(next)
  }

  function addTurn() {
    const last = turns[turns.length - 1]
    const speaker = last && last.speaker === 'User' ? 'Assistant' : 'User'
    setTurns([...turns, { speaker, text: '' }])
  }

  function removeTurn(i) {
    setTurns(turns.filter((_, idx) => idx !== i))
  }

  async function run() {
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const payload = { task, scorer, level: level / 100, backend: 'groq' }
      if (task === 'conversation') {
        Object.assign(payload, {
          turns, query: convQuery, strategy,
          max_turns: Math.min(maxTurns, turns.length), max_tokens: maxTokens, compress_conversation: compressConv,
        })
      } else {
        Object.assign(payload, { text, query: task === 'qa' ? query : '' })
      }
      setResult(await api.compare(payload))
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const taskResult = result && result.task === task ? result : null
  const s = taskResult?.savings

  return (
    <section id="compare">
      <div className="wrap">
        <div className="eyebrow">Interactive · live LLM call</div>
        <h2>With vs Without TRIM</h2>
        <p style={{ color: 'var(--ink-dim)', maxWidth: 680 }}>
          The same task is sent to the LLM twice: once with the full context, once through TRIM.
          Compare the answers, and what each one cost. Needs <code>GROQ_API_KEY</code> on the backend,
          and each run makes two LLM calls.
        </p>

        <div className="tabs">
          {TASKS.map(t => (
            <button key={t.id} className={`tab ${task === t.id ? 'active' : ''}`} onClick={() => switchTask(t.id)}>
              {t.label}
            </button>
          ))}
        </div>

        <div className="panel" style={{ marginTop: 14 }}>
          {task !== 'conversation' ? (
            <>
              <h3>{task === 'qa' ? 'PASSAGE + QUESTION' : 'TEXT TO SUMMARIZE'}</h3>
              <textarea value={text} onChange={e => setText(e.target.value)} />
              {task === 'qa' && (
                <div className="controls">
                  <input type="text" placeholder="Ask a question about the passage"
                    value={query} onChange={e => setQuery(e.target.value)} style={{ flex: 1, minWidth: 220 }} />
                </div>
              )}
              <div className="controls">
                <select value={scorer} onChange={e => setScorer(e.target.value)}>
                  <option value="tfidf">TF-IDF</option>
                  <option value="bi_encoder">Bi-encoder</option>
                  <option value="cross_encoder">Cross-encoder</option>
                </select>
                <div className="level-row">
                  Keep {level}%
                  <input type="range" min="20" max="90" value={level} onChange={e => setLevel(+e.target.value)} />
                </div>
              </div>
              {task === 'summarization' && (
                <div className="note">
                  A summary has no question, so sentences are ranked against a generic
                  "main points" query before compressing.
                </div>
              )}
            </>
          ) : (
            <>
              <h3>CONVERSATION + FINAL QUESTION</h3>
              {turns.map((t, i) => (
                <div className="chat-row" key={i}>
                  <select value={t.speaker} onChange={e => updateTurn(i, 'speaker', e.target.value)} style={{ width: 90 }}>
                    <option>User</option>
                    <option>Assistant</option>
                  </select>
                  <input type="text" value={t.text} onChange={e => updateTurn(i, 'text', e.target.value)} />
                  <button className="small-btn" onClick={() => removeTurn(i)} disabled={turns.length <= 1}
                    title="Remove this turn">×</button>
                </div>
              ))}
              <button className="small-btn" onClick={addTurn} style={{ marginBottom: 6, cursor: 'pointer' }}>+ Add turn</button>
              <input type="text" value={convQuery} onChange={e => setConvQuery(e.target.value)}
                placeholder="Final question the LLM should answer" style={{ width: '100%', marginTop: 6 }} />
              <div className="controls">
                <select value={strategy} onChange={e => setStrategy(e.target.value)}>
                  <option value="sliding_window">Sliding window</option>
                  <option value="relevance_aware">Relevance aware</option>
                  <option value="hybrid_scoring">Hybrid (relevance + recency)</option>
                </select>
                {strategy === 'sliding_window' ? (
                  <div className="level-row">max turns <input type="range" min="1" max={Math.max(turns.length, 1)} value={Math.min(maxTurns, turns.length)} onChange={e => setMaxTurns(+e.target.value)} /> {maxTurns}</div>
                ) : (
                  <div className="level-row">max tokens <input type="range" min="20" max="200" step="10" value={maxTokens} onChange={e => setMaxTokens(+e.target.value)} /> {maxTokens}</div>
                )}
              </div>
              <div className="controls">
                <label className="level-row">
                  <input type="checkbox" checked={compressConv} onChange={e => setCompressConv(e.target.checked)} />
                  also compress the kept turns
                </label>
                {compressConv && (
                  <>
                    <select value={scorer} onChange={e => setScorer(e.target.value)}>
                      <option value="tfidf">TF-IDF</option>
                      <option value="bi_encoder">Bi-encoder</option>
                      <option value="cross_encoder">Cross-encoder</option>
                    </select>
                    <div className="level-row">
                      Keep {level}%
                      <input type="range" min="20" max="90" value={level} onChange={e => setLevel(+e.target.value)} />
                    </div>
                  </>
                )}
              </div>
            </>
          )}
          <div className="controls">
            <button className="primary" onClick={run} disabled={loading}>
              {loading ? 'Asking the LLM twice…' : 'Run with and without TRIM'}
            </button>
          </div>
          {error && <div className="error-box">Backend error: {error}</div>}
        </div>

        {taskResult && (
          <>
            <div className="savings-banner">
              <div className="stat">{s.input_tokens_pct}% fewer input tokens</div>
              <div className="stat">{s.total_tokens_pct}% fewer total tokens</div>
              <div className="stat">{s.cost_pct}% lower cost</div>
            </div>
            <div className="compare-grid">
              <Column title="WITHOUT TRIM (full context)" data={taskResult.baseline} />
              <Column title="WITH TRIM" data={taskResult.trim} trim />
            </div>
          </>
        )}
      </div>
    </section>
  )
}