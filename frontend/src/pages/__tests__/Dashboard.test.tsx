/**
 * Component tests for the `Dashboard` overview page.
 * Mocks health and summary API calls to verify totals and entity distribution
 * render correctly. Exists to catch UI regressions on the landing page.
 */
import { render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { Dashboard } from '../Dashboard'
import * as api from '../../services/api'

describe('Dashboard page', () => {
  it('renders live metrics from health and dashboard APIs', async () => {
    vi.spyOn(api, 'fetchHealth').mockResolvedValueOnce({
      status: 'ok',
      app: 'GraphMind',
      environment: 'development',
      neo4j: 'connected',
    })
    vi.spyOn(api, 'fetchDashboard').mockResolvedValueOnce({
      total_documents: 4,
      total_entities: 25,
      total_relationships: 19,
      entity_distribution: [{ entity_type: 'Person', count: 6 }],
      recent_uploads: [],
      recent_questions: [],
    })

    render(<Dashboard />)

    await waitFor(() => {
      expect(screen.getByText('4')).toBeInTheDocument()
      expect(screen.getByText('25')).toBeInTheDocument()
      expect(screen.getByText('19')).toBeInTheDocument()
      expect(screen.getByText('Person')).toBeInTheDocument()
    })
  })
})
