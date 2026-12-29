/**
 * Vitest unit/component test runner configuration for the frontend.
 * Configures the jsdom browser environment, global test helpers, and setup
 * file. Exists to run React component tests independently of Vite's build config.
 */
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  plugins: [react()],
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: './src/test/setup.ts',
  },
})
