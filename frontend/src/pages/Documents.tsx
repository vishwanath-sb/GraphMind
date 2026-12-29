/**
 * Document management page for uploading, extracting, and deleting source files.
 * Lists ingested PDF/DOCX/TXT documents with chunk counts and status badges,
 * triggers Neo4j graph extraction, and supports deletion. Exists as the user
 * entry point for the document ingestion pipeline.
 */
import { useEffect, useState } from 'react'
import { FileText, Loader2, Sparkles, Trash2, Upload } from 'lucide-react'
import {
  deleteDocument,
  extractDocumentGraph,
  listDocuments,
  uploadDocument,
} from '../services/api'
import type { DocumentItem } from '../types/api'

const STATUS_BADGE: Record<string, string> = {
  uploaded: 'bg-slate-500/20 text-slate-300 border-slate-500/30',
  processing: 'bg-amber-500/20 text-amber-300 border-amber-500/30',
  chunked: 'bg-sky-500/20 text-sky-300 border-sky-500/30',
  completed: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/30',
  failed: 'bg-rose-500/20 text-rose-300 border-rose-500/30',
}

export function Documents() {
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [extractingId, setExtractingId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [message, setMessage] = useState<string | null>(null)

  async function refreshDocuments() {
    try {
      setLoading(true)
      const data = await listDocuments()
      setDocuments(data.documents)
      setError(null)
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to load documents')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void refreshDocuments()
  }, [])

  async function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (!file) return
    e.target.value = ''

    try {
      setUploading(true)
      setError(null)
      setMessage(null)
      const created = await uploadDocument(file)
      setMessage(`Uploaded "${created.filename}" (${created.chunk_count} chunks).`)
      await refreshDocuments()
    } catch (err: unknown) {
      const detail =
        (err as { response?: { data?: { detail?: string } } })?.response?.data
          ?.detail ||
        (err instanceof Error ? err.message : 'Upload failed')
      setError(detail)
    } finally {
      setUploading(false)
    }
  }

  async function handleExtract(docId: string) {
    try {
      setExtractingId(docId)
      setError(null)
      setMessage(null)
      const res = await extractDocumentGraph(docId)
      setMessage(
        `Extracted ${res.entities_extracted} entity mentions and ${res.relationships_extracted} relationships across ${res.chunks_processed} chunks.`,
      )
      await refreshDocuments()
    } catch (err: unknown) {
      const detail =
        (err as { response?: { data?: { detail?: string } } })?.response?.data
          ?.detail ||
        (err instanceof Error ? err.message : 'Extraction failed')
      setError(detail)
      await refreshDocuments()
    } finally {
      setExtractingId(null)
    }
  }

  async function handleDelete(docId: string, filename: string) {
    try {
      setError(null)
      await deleteDocument(docId)
      setMessage(`Deleted "${filename}" and its associated graph data.`)
      await refreshDocuments()
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Delete failed')
    }
  }

  return (
    <div className="p-8 max-w-5xl w-full mx-auto space-y-6">
      <div className="flex items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Documents</h2>
          <p className="text-sm text-slate-400">
            Upload PDF, DOCX, or TXT files and extract entities into Neo4j.
          </p>
        </div>

        <label className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-medium cursor-pointer transition-colors">
          {uploading ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <Upload className="h-4 w-4" />
          )}
          {uploading ? 'Uploading...' : 'Upload Document'}
          <input
            type="file"
            accept=".pdf,.docx,.txt"
            onChange={handleFileChange}
            disabled={uploading}
            className="hidden"
          />
        </label>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
          {error}
        </div>
      )}

      {message && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-300">
          {message}
        </div>
      )}

      <div className="rounded-xl border border-slate-800 bg-slate-900/60 overflow-hidden">
        {loading ? (
          <div className="p-8 text-center text-sm text-slate-400">
            Loading documents...
          </div>
        ) : documents.length === 0 ? (
          <div className="p-10 text-center space-y-2">
            <FileText className="h-8 w-8 text-slate-600 mx-auto" />
            <p className="text-sm text-slate-300">No documents uploaded yet.</p>
            <p className="text-xs text-slate-500">
              Upload a PDF, DOCX, or TXT file to begin building your knowledge graph.
            </p>
          </div>
        ) : (
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 bg-slate-900 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-4 py-3">File</th>
                <th className="px-4 py-3">Chunks</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {documents.map((doc) => (
                <tr key={doc.id} className="hover:bg-slate-800/30">
                  <td className="px-4 py-3">
                    <div className="font-medium text-slate-100">{doc.filename}</div>
                    <div className="text-xs text-slate-500">
                      {(doc.file_size / 1024).toFixed(1)} KB
                    </div>
                  </td>
                  <td className="px-4 py-3 text-slate-300">{doc.chunk_count}</td>
                  <td className="px-4 py-3">
                    <span
                      className={`inline-flex px-2.5 py-0.5 rounded-full text-xs font-medium border ${
                        STATUS_BADGE[doc.status] ?? STATUS_BADGE.uploaded
                      }`}
                    >
                      {doc.status}
                    </span>
                    {doc.error_message && (
                      <div className="text-xs text-rose-400 mt-1 max-w-xs truncate">
                        {doc.error_message}
                      </div>
                    )}
                  </td>
                  <td className="px-4 py-3 text-right space-x-2">
                    <button
                      type="button"
                      onClick={() => handleExtract(doc.id)}
                      disabled={extractingId === doc.id || doc.status === 'completed'}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 hover:bg-indigo-500/30 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
                    >
                      {extractingId === doc.id ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Sparkles className="h-3.5 w-3.5" />
                      )}
                      {extractingId === doc.id
                        ? 'Extracting...'
                        : doc.status === 'completed'
                          ? 'Extracted'
                          : 'Extract Graph'}
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDelete(doc.id, doc.filename)}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium text-rose-400 hover:bg-rose-500/15 transition-colors"
                      title="Delete document"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}
