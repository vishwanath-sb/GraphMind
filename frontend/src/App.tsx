/**
 * Root React component defining client-side routing for GraphMind.
 * Wraps the Dashboard, Documents, Graph Explorer, and Chat pages inside the
 * shared `AppLayout` shell. Exists to centralize the app's route table.
 */
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { AppLayout } from './components/layout/AppLayout'
import { Chat } from './pages/Chat'
import { Dashboard } from './pages/Dashboard'
import { Documents } from './pages/Documents'
import { GraphExplorer } from './pages/GraphExplorer'

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<AppLayout />}>
          <Route path="/" element={<Dashboard />} />
          <Route path="/documents" element={<Documents />} />
          <Route path="/graph" element={<GraphExplorer />} />
          <Route path="/chat" element={<Chat />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}

export default App
