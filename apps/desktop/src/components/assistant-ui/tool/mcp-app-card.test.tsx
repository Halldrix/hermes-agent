import { render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { McpAppCard } from './mcp-app-card'

const descriptor = {
  server: 'flint',
  tool: 'show',
  resourceUri: 'ui://flint-chart/view.html',
  mimeType: 'text/html;profile=mcp-app'
}

const result = {
  _meta: { flint: { board: { id: 'chart-x', kind: 'chart', charts: [] } } },
  content: [{ type: 'text', text: 'The chart is on screen' }],
  structuredContent: { flint: { board: { id: 'chart-x', kind: 'chart', charts: [] } } }
}

describe('McpAppCard', () => {
  it('falls back to children when the resource fetch fails', async () => {
    render(
      <McpAppCard
        descriptor={descriptor}
        fetchResource={async () => {
          throw new Error('down')
        }}
        result={result}
      >
        <div>json fallback</div>
      </McpAppCard>
    )

    expect(await screen.findByText('json fallback')).toBeTruthy()
  })

  it('renders the app frame when the resource arrives', async () => {
    const fetchResource = vi.fn(async () => ({
      uri: 'ui://flint-chart/view.html',
      mimeType: 'text/html;profile=mcp-app',
      html: '<!doctype html><html><body>flint app</body></html>'
    }))

    const { container } = render(
      <McpAppCard descriptor={descriptor} fetchResource={fetchResource} result={result}>
        <div>json fallback</div>
      </McpAppCard>
    )

    expect(fetchResource).toHaveBeenCalledWith(descriptor)
    await waitFor(() => expect(container.querySelector('iframe')).toBeTruthy())
    const frame = container.querySelector('iframe')
    expect(frame?.getAttribute('sandbox')).toContain('allow-scripts')
    expect(screen.queryByText('json fallback')).toBeNull()
  })
})
