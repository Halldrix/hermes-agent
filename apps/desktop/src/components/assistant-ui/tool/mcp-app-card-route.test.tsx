// @vitest-environment jsdom
import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const mocks = vi.hoisted(() => ({ requestGatewayForActiveRoute: vi.fn() }))

vi.mock('@/store/gateway', () => ({ activeGatewayProfileKey: () => 'default' }))
vi.mock('@/store/active-route-request', () => ({
  requestGatewayForActiveRoute: mocks.requestGatewayForActiveRoute
}))

const { McpAppCard } = await import('./mcp-app-card')

const descriptor = {
  server: 'flint',
  tool: 'show',
  resourceUri: 'ui://flint-chart/view.html',
  mimeType: 'text/html;profile=mcp-app'
}

afterEach(() => {
  cleanup()
  mocks.requestGatewayForActiveRoute.mockReset()
})

describe('McpAppCard routing', () => {
  it('fetches the app resource through the active connection route, not the primary profile', async () => {
    mocks.requestGatewayForActiveRoute.mockResolvedValue({
      uri: descriptor.resourceUri,
      mimeType: descriptor.mimeType,
      html: '<!doctype html><html><body>app</body></html>'
    })

    render(<McpAppCard descriptor={descriptor} result={{}} />)

    await waitFor(() =>
      expect(mocks.requestGatewayForActiveRoute).toHaveBeenCalledWith(
        'default',
        'mcp.apps.fetch_resource',
        { name: 'flint', uri: descriptor.resourceUri }
      )
    )
  })
})
