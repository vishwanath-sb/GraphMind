/**
 * Vite build and dev-server configuration for the GraphMind frontend.
 * Enables the React and Tailwind CSS v4 plugins. Exists to define how source
 * modules are compiled and served during development and production builds.
 */
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
})
