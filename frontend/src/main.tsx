/**
 * Browser entry point that mounts the React application into `#root`.
 * Imports global styles and renders `<App />` inside `StrictMode`. Exists to
 * bootstrap the frontend bundle loaded by `index.html`.
 */
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
