// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'
import { $toolDisclosureStates } from '@/store/tool-view'

vi.mock('@assistant-ui/react', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useAuiState: (select: (state: unknown) => unknown) =>
    select({ message: { id: 'msg-1', status: { type: 'complete' } }, thread: { isRunning: false } })
}))

const { ToolFallback } = await import('./fallback')

afterEach(() => {
  cleanup()
  $connection.set(null)
  $toolDisclosureStates.set({})
})

describe('MCP App inline card', () => {
  it('opens a row carrying an MCP App by default so the card shows without a click', () => {
    render(
      <ToolFallback
        {...({
          args: { chart: { data: { values: [] }, chart_spec: { chartType: 'Bar Chart' } } },
          result: JSON.stringify({
            result: 'ok',
            structuredContent: { flint: { board: { id: 'chart-x', kind: 'chart', charts: [] } } },
            _meta: {}
          }),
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
        } as unknown as ComponentProps<typeof ToolFallback>)}
      />
    )

    expect(screen.getByRole('button', { expanded: true })).toBeTruthy()
  })
})
