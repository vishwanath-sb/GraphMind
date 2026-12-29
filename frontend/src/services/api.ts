/**
 * Centralized Axios HTTP client and typed API helper functions for GraphMind.
 * Wraps every backend endpoint (health, documents, graph, chat, dashboard) with
 * shared base URL and timeout settings. Exists to keep network calls out of UI
 * components and enforce response typing.
 */
import axios from 'axios'
import type {
  ChatResponse,
  DashboardSummary,
  DocumentExtractionResponse,
  DocumentItem,
  DocumentListResponse,
  EntityDetailResponse,
  GraphDataResponse,
  RetrievalMode,
} from '../types/api'

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

export const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 60000,
})

export interface HealthResponse {
  status: string
  app: string
  environment: string
  neo4j: string
}

export async function fetchHealth(): Promise<HealthResponse> {
  const response = await api.get<HealthResponse>('/health')
  return response.data
}

export async function listDocuments(): Promise<DocumentListResponse> {
  const response = await api.get<DocumentListResponse>('/api/documents')
  return response.data
}

export async function uploadDocument(file: File): Promise<DocumentItem> {
  const formData = new FormData()
  formData.append('file', file)
  const response = await api.post<DocumentItem>('/api/documents/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return response.data
}

export async function extractDocumentGraph(
  documentId: string,
): Promise<DocumentExtractionResponse> {
  const response = await api.post<DocumentExtractionResponse>(
    `/api/documents/${documentId}/extract`,
    null,
    { timeout: 180000 },
  )
  return response.data
}

export async function deleteDocument(documentId: string): Promise<void> {
  await api.delete(`/api/documents/${documentId}`)
}

export async function fetchGraph(params?: {
  entity_type?: string
  relationship_type?: string
  search?: string
  limit?: number
}): Promise<GraphDataResponse> {
  const response = await api.get<GraphDataResponse>('/api/graph', { params })
  return response.data
}

export async function fetchEntityDetail(
  entityId: string,
): Promise<EntityDetailResponse> {
  const response = await api.get<EntityDetailResponse>(
    `/api/graph/entities/${entityId}`,
  )
  return response.data
}

export async function fetchEntityNeighbors(
  entityId: string,
): Promise<GraphDataResponse> {
  const response = await api.get<GraphDataResponse>(
    `/api/graph/entities/${entityId}/neighbors`,
  )
  return response.data
}

export async function fetchShortestPath(
  sourceId: string,
  targetId: string,
): Promise<GraphDataResponse> {
  const response = await api.get<GraphDataResponse>('/api/graph/path', {
    params: { source_id: sourceId, target_id: targetId },
  })
  return response.data
}

export async function askQuestion(
  question: string,
  topK = 5,
  retrievalMode: RetrievalMode = 'hybrid',
): Promise<ChatResponse> {
  const response = await api.post<ChatResponse>('/api/chat', {
    question,
    top_k: topK,
    retrieval_mode: retrievalMode,
  })
  return response.data
}

export async function fetchDashboard(): Promise<DashboardSummary> {
  const response = await api.get<DashboardSummary>('/api/dashboard')
  return response.data
}
