/**
 * Global Vitest setup file executed before frontend component tests.
 * Registers `@testing-library/jest-dom` DOM matchers (e.g. `toBeInTheDocument`).
 * Exists so every test file shares consistent assertion helpers automatically.
 */
import '@testing-library/jest-dom/vitest'
