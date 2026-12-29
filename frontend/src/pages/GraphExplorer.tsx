/**
 * Interactive Knowledge Graph Explorer built with React Flow (`@xyflow/react`).
 * Supports searching, entity/relationship filtering, node/edge inspection with
 * source provenance, neighbor expansion, and shortest-path highlighting. Exists
 * to let users visually explore and verify extracted graph knowledge.
 */
import { useCallback, useEffect, useState } from 'react'
import {
  Background,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  useEdgesState,
  useNodesState,
  type Edge,
  type Node,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { Expand, GitCommitHorizontal, Search, X } from 'lucide-react'
import {
  fetchEntityDetail,
  fetchEntityNeighbors,
  fetchGraph,
  fetchShortestPath,
} from '../services/api'
import type {
  EntityDetailResponse,
  GraphEdgeData,
  GraphNodeData,
} from '../types/api'

const CATEGORY_COLORS: Record<string, { bg: string; border: string }> = {
  Person: { bg: '#1e1b4b', border: '#818cf8' },
  Organization: { bg: '#172554', border: '#60a5fa' },
  Company: { bg: '#0c4a6e', border: '#38bdf8' },
  Technology: { bg: '#064e3b', border: '#34d399' },
  Product: { bg: '#3b0764', border: '#c084fc' },
  Concept: { bg: '#451a03', border: '#fbbf24' },
  Location: { bg: '#4c0519', border: '#fb7185' },
  Process: { bg: '#1e293b', border: '#94a3b8' },
  Department: { bg: '#312e81', border: '#a5b4fc' },
}

function layoutNodes(
  rawNodes: GraphNodeData[],
  highlightedIds: Set<string>,
): Node[] {
  const cols = Math.max(1, Math.ceil(Math.sqrt(rawNodes.length)))
  return rawNodes.map((n, index) => {
    const col = index % cols
    const row = Math.floor(index / cols)
    const colors = CATEGORY_COLORS[n.entity_type] ?? {
      bg: '#1e293b',
      border: '#64748b',
    }
    const isHighlighted = highlightedIds.has(n.id)

    return {
      id: n.id,
      position: { x: col * 240 + (row % 2) * 40, y: row * 140 },
      data: {
        label: (
          <div className="text-left">
            <div className="text-[10px] uppercase tracking-wider opacity-75">
              {n.entity_type}
            </div>
            <div className="font-semibold text-xs text-white truncate max-w-[160px]">
              {n.name}
            </div>
          </div>
        ),
        raw: n,
      },
      style: {
        background: colors.bg,
        border: isHighlighted
          ? '2px solid #facc15'
          : `1.5px solid ${colors.border}`,
        borderRadius: 10,
        padding: '8px 12px',
        color: '#f8fafc',
        boxShadow: isHighlighted
          ? '0 0 16px rgba(250, 204, 21, 0.45)'
          : '0 4px 12px rgba(0,0,0,0.35)',
        width: 185,
      },
    }
  })
}

function buildFlowEdges(
  rawEdges: GraphEdgeData[],
  highlightedEdgeIds: Set<string>,
): Edge[] {
  return rawEdges.map((e) => {
    const isHighlighted = highlightedEdgeIds.has(e.id)
    return {
      id: e.id,
      source: e.source_id,
      target: e.target_id,
      label: e.type,
      animated: isHighlighted,
      markerEnd: {
        type: MarkerType.ArrowClosed,
        color: isHighlighted ? '#facc15' : '#64748b',
      },
      style: {
        stroke: isHighlighted ? '#facc15' : '#64748b',
        strokeWidth: isHighlighted ? 2.5 : 1.5,
      },
      labelStyle: {
        fill: isHighlighted ? '#fef08a' : '#cbd5e1',
        fontSize: 10,
        fontWeight: 600,
      },
      labelBgStyle: {
        fill: '#0f172a',
        fillOpacity: 0.85,
      },
      data: { raw: e },
    }
  })
}

export function GraphExplorer() {
  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([])
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([])

  const [rawNodes, setRawNodes] = useState<GraphNodeData[]>([])
  const [rawEdges, setRawEdges] = useState<GraphEdgeData[]>([])
  const [entityTypes, setEntityTypes] = useState<string[]>([])
  const [relTypes, setRelTypes] = useState<string[]>([])

  const [search, setSearch] = useState('')
  const [entityTypeFilter, setEntityTypeFilter] = useState('')
  const [relTypeFilter, setRelTypeFilter] = useState('')

  const [selectedEntity, setSelectedEntity] =
    useState<EntityDetailResponse | null>(null)
  const [selectedEdge, setSelectedEdge] = useState<GraphEdgeData | null>(null)

  const [pathSource, setPathSource] = useState('')
  const [pathTarget, setPathTarget] = useState('')
  const [highlightedNodeIds, setHighlightedNodeIds] = useState<Set<string>>(
    new Set(),
  )
  const [highlightedEdgeIds, setHighlightedEdgeIds] = useState<Set<string>>(
    new Set(),
  )
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const loadGraph = useCallback(async () => {
    try {
      setLoading(true)
      const data = await fetchGraph({
        entity_type: entityTypeFilter || undefined,
        relationship_type: relTypeFilter || undefined,
        search: search.trim() || undefined,
      })
      setRawNodes(data.nodes)
      setRawEdges(data.edges)
      setEntityTypes(data.entity_types)
      setRelTypes(data.relationship_types)
      setError(null)
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to load graph')
    } finally {
      setLoading(false)
    }
  }, [entityTypeFilter, relTypeFilter, search])

  useEffect(() => {
    void loadGraph()
  }, [loadGraph])

  useEffect(() => {
    setNodes(layoutNodes(rawNodes, highlightedNodeIds))
    setEdges(buildFlowEdges(rawEdges, highlightedEdgeIds))
  }, [rawNodes, rawEdges, highlightedNodeIds, highlightedEdgeIds, setNodes, setEdges])

  async function handleNodeClick(_: React.MouseEvent, node: Node) {
    setSelectedEdge(null)
    try {
      const detail = await fetchEntityDetail(node.id)
      setSelectedEntity(detail)
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to load entity details')
    }
  }

  function handleEdgeClick(_: React.MouseEvent, edge: Edge) {
    setSelectedEntity(null)
    const raw = (edge.data as { raw?: GraphEdgeData } | undefined)?.raw
    if (raw) {
      setSelectedEdge(raw)
    }
  }

  async function handleExpandNeighbors(entityId: string) {
    try {
      const data = await fetchEntityNeighbors(entityId)
      setRawNodes((prev) => {
        const existing = new Set(prev.map((n) => n.id))
        const additions = data.nodes.filter((n) => !existing.has(n.id))
        return [...prev, ...additions]
      })
      setRawEdges((prev) => {
        const existing = new Set(prev.map((e) => e.id))
        const additions = data.edges.filter((e) => !existing.has(e.id))
        return [...prev, ...additions]
      })
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to expand neighbors')
    }
  }

  async function handleFindPath() {
    if (!pathSource || !pathTarget || pathSource === pathTarget) return
    try {
      const data = await fetchShortestPath(pathSource, pathTarget)
      if (data.nodes.length === 0) {
        setError('No path found between the selected entities.')
        setHighlightedNodeIds(new Set())
        setHighlightedEdgeIds(new Set())
        return
      }
      setError(null)
      setHighlightedNodeIds(new Set(data.nodes.map((n) => n.id)))
      setHighlightedEdgeIds(new Set(data.edges.map((e) => e.id)))
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Path query failed')
    }
  }

  function clearPathHighlight() {
    setHighlightedNodeIds(new Set())
    setHighlightedEdgeIds(new Set())
    setPathSource('')
    setPathTarget('')
  }

  return (
    <div className="h-screen flex flex-col">
      <div className="border-b border-slate-800 bg-slate-900/80 p-3 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[200px] max-w-xs">
          <Search className="h-4 w-4 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search entities..."
            className="w-full pl-9 pr-3 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-indigo-500"
          />
        </div>

        <select
          value={entityTypeFilter}
          onChange={(e) => setEntityTypeFilter(e.target.value)}
          className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-sm text-slate-200"
        >
          <option value="">All Entity Types</option>
          {entityTypes.map((t) => (
            <option key={t} value={t}>
              {t}
            </option>
          ))}
        </select>

        <select
          value={relTypeFilter}
          onChange={(e) => setRelTypeFilter(e.target.value)}
          className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-sm text-slate-200"
        >
          <option value="">All Relationships</option>
          {relTypes.map((t) => (
            <option key={t} value={t}>
              {t}
            </option>
          ))}
        </select>

        <div className="flex items-center gap-2 ml-auto">
          <select
            value={pathSource}
            onChange={(e) => setPathSource(e.target.value)}
            className="px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-xs text-slate-200 max-w-[140px]"
          >
            <option value="">Path From...</option>
            {rawNodes.map((n) => (
              <option key={n.id} value={n.id}>
                {n.name}
              </option>
            ))}
          </select>
          <select
            value={pathTarget}
            onChange={(e) => setPathTarget(e.target.value)}
            className="px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-xs text-slate-200 max-w-[140px]"
          >
            <option value="">Path To...</option>
            {rawNodes.map((n) => (
              <option key={n.id} value={n.id}>
                {n.name}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={handleFindPath}
            disabled={!pathSource || !pathTarget || pathSource === pathTarget}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-amber-500/20 text-amber-300 border border-amber-500/30 text-xs font-medium hover:bg-amber-500/30 disabled:opacity-40"
          >
            <GitCommitHorizontal className="h-3.5 w-3.5" />
            Path
          </button>
          {highlightedNodeIds.size > 0 && (
            <button
              type="button"
              onClick={clearPathHighlight}
              className="text-xs text-slate-400 hover:text-white px-2 py-1"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="bg-rose-500/15 border-b border-rose-500/30 px-4 py-2 text-xs text-rose-300">
          {error}
        </div>
      )}

      <div className="flex-1 relative flex min-h-0">
        <div className="flex-1 h-full">
          {loading ? (
            <div className="h-full flex items-center justify-center text-sm text-slate-400">
              Loading knowledge graph...
            </div>
          ) : (
            <ReactFlow
              nodes={nodes}
              edges={edges}
              onNodesChange={onNodesChange}
              onEdgesChange={onEdgesChange}
              onNodeClick={handleNodeClick}
              onEdgeClick={handleEdgeClick}
              fitView
            >
              <Background color="#1e293b" gap={20} />
              <Controls />
              <MiniMap
                nodeColor="#6366f1"
                maskColor="rgba(15, 23, 42, 0.75)"
              />
            </ReactFlow>
          )}
        </div>

        {(selectedEntity || selectedEdge) && (
          <aside className="w-80 shrink-0 border-l border-slate-800 bg-slate-900 p-4 overflow-y-auto space-y-4">
            <div className="flex items-start justify-between gap-2">
              <h3 className="text-sm font-semibold text-white">
                {selectedEntity ? selectedEntity.entity.name : selectedEdge?.type}
              </h3>
              <button
                type="button"
                onClick={() => {
                  setSelectedEntity(null)
                  setSelectedEdge(null)
                }}
                className="text-slate-400 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {selectedEntity && (
              <div className="space-y-4 text-xs">
                <div>
                  <span className="inline-block px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-300 border border-indigo-500/30">
                    {selectedEntity.entity.entity_type}
                  </span>
                </div>

                {selectedEntity.entity.description && (
                  <p className="text-slate-300 leading-relaxed">
                    {selectedEntity.entity.description}
                  </p>
                )}

                <button
                  type="button"
                  onClick={() => handleExpandNeighbors(selectedEntity.entity.id)}
                  className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-medium transition-colors"
                >
                  <Expand className="h-3.5 w-3.5" />
                  Expand Neighbors
                </button>

                <div className="space-y-2">
                  <div className="uppercase tracking-wider text-slate-400 font-semibold">
                    Source Evidence ({selectedEntity.provenance.length})
                  </div>
                  {selectedEntity.provenance.map((p) => (
                    <div
                      key={`${p.chunk_id}-${p.evidence.slice(0, 12)}`}
                      className="rounded-lg border border-slate-800 bg-slate-950 p-2.5 space-y-1"
                    >
                      <div className="text-indigo-300 font-medium">
                        {p.filename} (chunk {p.chunk_index})
                      </div>
                      <p className="text-slate-400 italic">"{p.evidence}"</p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {selectedEdge && (
              <div className="space-y-3 text-xs">
                <div className="text-slate-400">
                  Confidence:{' '}
                  <span className="text-slate-200 font-medium">
                    {(selectedEdge.confidence * 100).toFixed(0)}%
                  </span>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950 p-2.5 space-y-1">
                  <div className="uppercase tracking-wider text-slate-400 font-semibold">
                    Supporting Evidence
                  </div>
                  <p className="text-slate-300 italic">
                    "{selectedEdge.evidence || 'No evidence recorded.'}"
                  </p>
                </div>
              </div>
            )}
          </aside>
        )}
      </div>
    </div>
  )
}
