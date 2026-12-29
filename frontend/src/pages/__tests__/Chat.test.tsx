/**
 * Component tests for the Ask GraphMind `Chat` page.
 * Verifies retrieval mode selection, question submission payloads, and rendering
 * of retrieval metadata and source citations. Exists to guard the Chat UI flow.
 */
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { Chat } from '../Chat'
import * as api from '../../services/api'

describe('Chat page', () => {
  it('submits a question with selected retrieval mode and renders metadata and citations', async () => {
    const askSpy = vi.spyOn(api, 'askQuestion').mockResolvedValueOnce({
      question: 'Who leads Atlas?',
      answer: '**Maya Chen** leads Enterprise Platforms.',
      retrieval_mode: 'vector',
      graph_facts: [
        {
          source: 'Maya Chen',
          relationship: 'LEADS',
          target: 'Enterprise Platforms',
          evidence: 'Maya Chen leads Enterprise Platforms.',
          filename: 'atlas.pdf',
          hop_distance: 1,
        },
      ],
      citations: [
        {
          document_id: 'doc-1',
          filename: 'atlas.pdf',
          chunk_id: 'doc-1_chunk_0',
          chunk_index: 0,
          page_number: 2,
          excerpt: 'Maya Chen leads Enterprise Platforms.',
          score: 0.91,
        },
      ],
      retrieval_metadata: {
        vector_chunks: 1,
        graph_entities: 2,
        graph_relationships: 1,
        source_documents: ['atlas.pdf'],
        latency_ms: 42.5,
        warnings: [],
      },
    })

    render(<Chat />)

    fireEvent.click(screen.getByRole('button', { name: /vector rag/i }))

    const input = screen.getByPlaceholderText(/ask a question/i)
    fireEvent.change(input, { target: { value: 'Who leads Atlas?' } })
    fireEvent.click(screen.getByRole('button', { name: /ask/i }))

    await waitFor(() => {
      expect(askSpy).toHaveBeenCalledWith('Who leads Atlas?', 5, 'vector')
      expect(screen.getAllByText('Maya Chen').length).toBeGreaterThanOrEqual(1)
      expect(screen.getByText(/atlas\.pdf · page 2 · chunk 0/i)).toBeInTheDocument()
      expect(screen.getByText(/1 chunks · 2 entities · 1 rels/i)).toBeInTheDocument()
    })
  })
})
