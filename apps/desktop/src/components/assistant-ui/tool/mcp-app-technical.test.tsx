// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import type { ComponentProps, ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'
import { $toolDisclosureStates, setHideCodeDiffs, setToolViewMode } from '@/store/tool-view'

vi.mock('@assistant-ui/react', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useAuiState: (select: (state: unknown) => unknown) =>
    select({ message: { id: 'msg-1', status: { type: 'complete' } }, thread: { isRunning: false } })
}))

vi.mock('./mcp-app-card', () => ({
  McpAppCard: ({ children }: { children?: ReactNode }) => <div data-testid="mcp-app-card">{children}</div>
}))

const { ToolFallback } = await import('./fallback')

const props = {
  args: { chart: {} },
  result: JSON.stringify({ result: 'ok', structuredContent: {}, _meta: {} }),
  toolCallId: 'call-show',
  toolName: 'mcp__flint__show',
  toolResultMetadata: {
    mcp_app: {
      server: 'flint',
      tool: 'show',
      resourceUri: 'ui://flint-chart/view.html',
      mimeType: 'text/html;profile=mcp-app'
    }
  }
} as unknown as ComponentProps<typeof ToolFallback>

afterEach(() => {
  cleanup()
  $connection.set(null)
  $toolDisclosureStates.set({})
  setToolViewMode('product')
  setHideCodeDiffs(false)
})

describe('MCP App card in technical tool view', () => {
  it('renders the card alongside the raw payload instead of hiding it', () => {
    setToolViewMode('technical')
    render(<ToolFallback {...props} />)

    expect(screen.getByTestId('mcp-app-card')).toBeTruthy()
  })
})
