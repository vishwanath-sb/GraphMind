/**
 * Shared TypeScript interfaces and union types matching backend Pydantic schemas.
 * Covers documents, graph nodes/edges, provenance, retrieval modes, chat
 * responses, and dashboard metrics. Exists to keep the frontend strictly typed
 * against the FastAPI JSON contract.
 */
export type DocumentStatus =
  | 'uploaded'
  | 'processing'
  | 'chunked'
  | 'completed'
  | 'failed'

export interface DocumentItem {
  id: string
  filename: string
  file_size: number
  file_hash: string
  status: DocumentStatus
  chunk_count: number
  error_message: string | null
  created_at: string
}

export interface DocumentListResponse {
  documents: DocumentItem[]
  total: number
}

export interface DocumentExtractionResponse {
  document_id: string
  status: DocumentStatus
  chunks_processed: number
  entities_extracted: number
  relationships_extracted: number
}

export interface GraphNodeData {
  id: string
  name: string
  normalized_name: string
  entity_type: string
  description: string
}

export interface GraphEdgeData {
  id: string
  source_id: string
  target_id: string
  type: string
  evidence: string
  document_id: string
  confidence: number
}

export interface GraphDataResponse {
  nodes: GraphNodeData[]
  edges: GraphEdgeData[]
  entity_types: string[]
  relationship_types: string[]
}

export interface EntityProvenance {
  document_id: string
  filename: string
  chunk_id: string
  chunk_index: number
  evidence: string
}

export interface EntityDetailResponse {
  entity: GraphNodeData
  provenance: EntityProvenance[]
  neighbors: GraphNodeData[]
  edges: GraphEdgeData[]
}

export type RetrievalMode = 'vector' | 'graph' | 'hybrid'

export interface SourceCitation {
  document_id: string
  filename: string
  chunk_id: string
  chunk_index: number
  page_number?: number | null
  excerpt: string
  score: number | null
}

export interface GraphFact {
  source: string
  relationship: string
  target: string
  evidence: string
  document_id?: string
  filename?: string
  hop_distance?: number
}

export interface RetrievalMetadata {
  vector_chunks: number
  graph_entities: number
  graph_relationships: number
  source_documents: string[]
  latency_ms: number
  warnings: string[]
}

export interface ChatResponse {
  question: string
  answer: string
  retrieval_mode: RetrievalMode
  citations: SourceCitation[]
  graph_facts: GraphFact[]
  retrieval_metadata: RetrievalMetadata
}

export interface DashboardSummary {
  total_documents: number
  total_entities: number
  total_relationships: number
  entity_distribution: { entity_type: string; count: number }[]
  recent_uploads: {
    id: string
    filename: string
    status: string
    chunk_count: number
    created_at: string
  }[]
  recent_questions: {
    id: string
    question: string
    answer_preview: string
    created_at: string
  }[]
}
