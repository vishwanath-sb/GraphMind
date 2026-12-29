/**
 * Overview Dashboard page displaying live GraphMind health and analytics.
 * Fetches `/health` and `/api/dashboard` to show API/Neo4j status, entity and
 * relationship totals, entity-type distribution, recent uploads, and recent
 * questions. Exists as the landing view summarizing workspace state.
 */
import { useEffect, useState } from 'react'
import { FileText, GitFork, MessageSquare, Network } from 'lucide-react'
import {
  fetchDashboard,
  fetchHealth,
  type HealthResponse,
} from '../services/api'
import type { DashboardSummary } from '../types/api'

export function Dashboard() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [summary, setSummary] = useState<DashboardSummary | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    Promise.all([fetchHealth(), fetchDashboard()])
      .then(([h, s]) => {
        setHealth(h)
        setSummary(s)
        setError(null)
      })
      .catch((err: unknown) =>
        setError(err instanceof Error ? err.message : 'Failed to load dashboard'),
      )
  }, [])

  const maxCategoryCount = Math.max(
    1,
    ...(summary?.entity_distribution.map((d) => d.count) ?? [1]),
  )

  return (
    <div className="p-8 max-w-6xl w-full mx-auto space-y-6">
      <div className="flex items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Dashboard</h2>
          <p className="text-sm text-slate-400">
            Knowledge graph analytics, recent uploads, and recent questions.
          </p>
        </div>

        {health && (
          <div className="flex items-center gap-3 text-xs px-3 py-1.5 rounded-full border border-slate-800 bg-slate-900">
            <span
              className={`h-2 w-2 rounded-full ${
                health.neo4j === 'connected' ? 'bg-emerald-400' : 'bg-rose-400'
              }`}
            />
            <span className="text-slate-300">
              API: {health.status} · Neo4j: {health.neo4j}
            </span>
          </div>
        )}
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 flex items-center justify-between">
          <div>
            <div className="text-xs uppercase tracking-wider text-slate-400">
              Total Documents
            </div>
            <div className="text-3xl font-bold text-white mt-1">
              {summary?.total_documents ?? '—'}
            </div>
          </div>
          <FileText className="h-7 w-7 text-indigo-400" />
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 flex items-center justify-between">
          <div>
            <div className="text-xs uppercase tracking-wider text-slate-400">
              Total Entities
            </div>
            <div className="text-3xl font-bold text-white mt-1">
              {summary?.total_entities ?? '—'}
            </div>
          </div>
          <Network className="h-7 w-7 text-emerald-400" />
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 flex items-center justify-between">
          <div>
            <div className="text-xs uppercase tracking-wider text-slate-400">
              Total Relationships
            </div>
            <div className="text-3xl font-bold text-white mt-1">
              {summary?.total_relationships ?? '—'}
            </div>
          </div>
          <GitFork className="h-7 w-7 text-sky-400" />
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
          <h3 className="text-sm font-semibold text-white">
            Entity Distribution
          </h3>
          {!summary || summary.entity_distribution.length === 0 ? (
            <p className="text-xs text-slate-500">
              No entities extracted yet.
            </p>
          ) : (
            <div className="space-y-2.5">
              {summary.entity_distribution.map((item) => (
                <div key={item.entity_type} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-300">{item.entity_type}</span>
                    <span className="text-slate-400 font-medium">
                      {item.count}
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-indigo-500"
                      style={{
                        width: `${(item.count / maxCategoryCount) * 100}%`,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
          <h3 className="text-sm font-semibold text-white">Recent Uploads</h3>
          {!summary || summary.recent_uploads.length === 0 ? (
            <p className="text-xs text-slate-500">No uploads yet.</p>
          ) : (
            <div className="space-y-2">
              {summary.recent_uploads.map((doc) => (
                <div
                  key={doc.id}
                  className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/60 px-3 py-2 text-xs"
                >
                  <div>
                    <div className="text-slate-200 font-medium">
                      {doc.filename}
                    </div>
                    <div className="text-slate-500">
                      {doc.chunk_count} chunks
                    </div>
                  </div>
                  <span className="px-2 py-0.5 rounded-full bg-slate-800 text-slate-300">
                    {doc.status}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-3">
        <div className="flex items-center gap-2">
          <MessageSquare className="h-4 w-4 text-indigo-400" />
          <h3 className="text-sm font-semibold text-white">Recent Questions</h3>
        </div>
        {!summary || summary.recent_questions.length === 0 ? (
          <p className="text-xs text-slate-500">
            No questions asked yet. Try the Ask GraphMind tab!
          </p>
        ) : (
          <div className="space-y-2">
            {summary.recent_questions.map((q) => (
              <div
                key={q.id}
                className="rounded-lg border border-slate-800/80 bg-slate-950/60 p-3 text-xs space-y-1"
              >
                <div className="text-indigo-300 font-medium">{q.question}</div>
                <div className="text-slate-400 line-clamp-2">
                  {q.answer_preview}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
