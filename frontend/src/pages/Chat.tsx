/**
 * Ask GraphMind chat page for grounded question answering over uploaded documents.
 * Lets users switch between Hybrid GraphRAG, Vector RAG, and GraphRAG modes,
 * submits questions, and displays Markdown answers, metadata, graph facts, and
 * source citations. Exists as the primary conversational query UI.
 */
import { useState } from 'react'
import { FileText, Loader2, Network, Send } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import { askQuestion } from '../services/api'
import type { ChatResponse, RetrievalMode } from '../types/api'

const SAMPLE_QUESTIONS = [
  'Which technologies are mentioned in the documents?',
  'Who works on or developed the key products?',
  'How are the main entities connected?',
]

const RETRIEVAL_MODES: { value: RetrievalMode; label: string; hint: string }[] = [
  { value: 'hybrid', label: 'Hybrid GraphRAG', hint: 'Vector + Graph + RRF' },
  { value: 'vector', label: 'Vector RAG', hint: 'Semantic chunks only' },
  { value: 'graph', label: 'GraphRAG', hint: 'Knowledge graph only' },
]

export function Chat() {
  const [question, setQuestion] = useState('')
  const [mode, setMode] = useState<RetrievalMode>('hybrid')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [history, setHistory] = useState<ChatResponse[]>([])

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    const trimmed = question.trim()
    if (!trimmed || loading) return

    try {
      setLoading(true)
      setError(null)
      const res = await askQuestion(trimmed, 5, mode)
      setHistory((prev) => [res, ...prev])
      setQuestion('')
    } catch (err: unknown) {
      const detail =
        (err as { response?: { data?: { detail?: string } } })?.response?.data
          ?.detail ||
        (err instanceof Error ? err.message : 'Failed to get answer')
      setError(detail)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="p-8 max-w-4xl w-full mx-auto space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">Ask GraphMind</h2>
        <p className="text-sm text-slate-400">
          Compare Vector RAG, GraphRAG, and Hybrid GraphRAG with RRF context fusion.
        </p>
      </div>

      <div
        className="flex flex-wrap gap-2"
        role="group"
        aria-label="Retrieval Mode"
      >
        {RETRIEVAL_MODES.map((opt) => {
          const active = mode === opt.value
          return (
            <button
              key={opt.value}
              type="button"
              onClick={() => setMode(opt.value)}
              aria-pressed={active}
              className={`px-3.5 py-2 rounded-xl border text-left transition-colors ${
                active
                  ? 'border-indigo-500 bg-indigo-500/15 text-white'
                  : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200'
              }`}
            >
              <div className="text-xs font-semibold">{opt.label}</div>
              <div className="text-[11px] opacity-75">{opt.hint}</div>
            </button>
          )
        })}
      </div>

      <form onSubmit={handleSubmit} className="flex gap-2">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about your uploaded documents..."
          className="flex-1 px-4 py-2.5 rounded-xl bg-slate-900 border border-slate-700 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-indigo-500"
        />
        <button
          type="submit"
          disabled={loading || question.trim().length < 2}
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white text-sm font-medium transition-colors"
        >
          {loading ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <Send className="h-4 w-4" />
          )}
          Ask
        </button>
      </form>

      <div className="flex flex-wrap gap-2">
        {SAMPLE_QUESTIONS.map((sample) => (
          <button
            key={sample}
            type="button"
            onClick={() => setQuestion(sample)}
            className="text-xs px-3 py-1.5 rounded-full border border-slate-800 bg-slate-900/70 text-slate-300 hover:border-indigo-500/40 hover:text-indigo-300 transition-colors"
          >
            {sample}
          </button>
        ))}
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
          {error}
        </div>
      )}

      <div className="space-y-6">
        {history.map((item, idx) => (
          <div
            key={`${item.question}-${item.retrieval_mode}-${idx}`}
            className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 space-y-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-sm font-semibold text-indigo-300">
                {item.question}
              </div>
              <div className="flex flex-wrap items-center gap-2 text-[11px]">
                <span className="px-2 py-0.5 rounded-full bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 uppercase font-medium">
                  {item.retrieval_mode}
                </span>
                {item.retrieval_metadata && (
                  <span className="text-slate-400">
                    {item.retrieval_metadata.vector_chunks} chunks ·{' '}
                    {item.retrieval_metadata.graph_entities} entities ·{' '}
                    {item.retrieval_metadata.graph_relationships} rels ·{' '}
                    {item.retrieval_metadata.latency_ms} ms
                  </span>
                )}
              </div>
            </div>

            {item.retrieval_metadata?.warnings?.length > 0 && (
              <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-300">
                {item.retrieval_metadata.warnings.join(' | ')}
              </div>
            )}

            <div className="text-sm text-slate-100 leading-relaxed space-y-2 [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:list-decimal [&_ol]:pl-5 [&_code]:bg-slate-950 [&_code]:px-1.5 [&_code]:py-0.5 [&_code]:rounded [&_code]:text-indigo-300 [&_strong]:text-white">
              <ReactMarkdown>{item.answer}</ReactMarkdown>
            </div>

            {item.graph_facts.length > 0 && (
              <div className="space-y-2 pt-2 border-t border-slate-800">
                <div className="flex items-center gap-1.5 text-xs uppercase tracking-wider text-slate-400 font-semibold">
                  <Network className="h-3.5 w-3.5" />
                  Graph Facts ({item.graph_facts.length})
                </div>
                <div className="flex flex-wrap gap-2">
                  {item.graph_facts.map((fact, fIdx) => (
                    <span
                      key={`${fact.source}-${fact.relationship}-${fact.target}-${fIdx}`}
                      title={fact.evidence}
                      className="text-xs px-2.5 py-1 rounded-lg bg-slate-950 border border-slate-800 text-slate-300"
                    >
                      <span className="text-white font-medium">{fact.source}</span>{' '}
                      <span className="text-indigo-400">[{fact.relationship}]</span>{' '}
                      <span className="text-white font-medium">{fact.target}</span>
                      {fact.hop_distance && fact.hop_distance > 1 && (
                        <span className="ml-1.5 text-[10px] text-amber-300">
                          (hop {fact.hop_distance})
                        </span>
                      )}
                      {fact.filename && (
                        <span className="ml-1.5 text-[10px] text-slate-500">
                          · {fact.filename}
                        </span>
                      )}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {item.citations.length > 0 && (
              <div className="space-y-2 pt-2 border-t border-slate-800">
                <div className="flex items-center gap-1.5 text-xs uppercase tracking-wider text-slate-400 font-semibold">
                  <FileText className="h-3.5 w-3.5" />
                  Source Citations ({item.citations.length})
                </div>
                <div className="grid gap-2">
                  {item.citations.map((cit) => (
                    <div
                      key={cit.chunk_id}
                      className="rounded-lg bg-slate-950 border border-slate-800 p-3 text-xs space-y-1"
                    >
                      <div className="flex items-center justify-between text-indigo-300 font-medium">
                        <span>
                          {cit.filename}
                          {cit.page_number != null ? ` · page ${cit.page_number}` : ''} · chunk {cit.chunk_index}
                        </span>
                        {cit.score !== null && (
                          <span className="text-slate-500">
                            score: {cit.score.toFixed(3)}
                          </span>
                        )}
                      </div>
                      <p className="text-slate-400 line-clamp-3">{cit.excerpt}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}
