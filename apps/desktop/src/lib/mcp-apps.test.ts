import { describe, expect, it, vi } from 'vitest'

import { createMcpAppBridge } from './mcp-apps'

const fakeWindow = () => ({ postMessage: vi.fn() })

const rpcMessage = (data: unknown, source: unknown) =>
  ({ data, origin: 'null', source }) as MessageEvent

const REAL_RESULT = {
  _meta: { flint: { board: { id: 'chart-x', kind: 'chart', charts: [] } } },
  content: [{ type: 'text', text: 'The chart is on screen' }],
  structuredContent: { flint: { board: { id: 'chart-x', kind: 'chart', charts: [] } } }
}

describe('createMcpAppBridge', () => {
  it('answers ui/initialize and sends exact envelopes', () => {
    const frame = fakeWindow()
    const bridge = createMcpAppBridge({
      iframeWindow: frame as unknown as Window,
      toolInfo: { name: 'show', inputSchema: { type: 'object' } },
      hostContext: { theme: 'light', locale: 'es-CO', timeZone: 'America/Bogota' }
    })

    bridge.handleMessage(
      rpcMessage(
        {
          jsonrpc: '2.0',
          id: 0,
          method: 'ui/initialize',
          params: { appInfo: { name: 'Flint', version: '1.0.1' }, protocolVersion: '2026-01-26' }
        },
        frame
      )
    )

    expect(frame.postMessage).toHaveBeenCalledTimes(1)
    const [initReply] = (frame.postMessage as ReturnType<typeof vi.fn>).mock.calls[0]
    expect(initReply).toMatchObject({
      jsonrpc: '2.0',
      id: 0,
      result: { protocolVersion: '2026-01-26', hostCapabilities: { serverTools: {} } }
    })
    expect(initReply.result.hostContext).toMatchObject({ theme: 'light', locale: 'es-CO' })

    bridge.sendToolInput({ chart: { data: { values: [] } } })
    const inputCall = (frame.postMessage as ReturnType<typeof vi.fn>).mock.calls.at(-1)
    expect(inputCall?.[0]).toMatchObject({
      jsonrpc: '2.0',
      method: 'ui/notifications/tool-input',
      params: { arguments: { chart: { data: { values: [] } } } }
    })

    bridge.sendToolResult(REAL_RESULT)
    const resultCall = (frame.postMessage as ReturnType<typeof vi.fn>).mock.calls.at(-1)
    expect(resultCall?.[0].params).toMatchObject({
      _meta: { flint: { board: { id: 'chart-x' } } },
      structuredContent: { flint: { board: { id: 'chart-x' } } }
    })
    // params is the CallToolResult itself, never wrapped again
    expect(resultCall?.[0].params.result).toBeUndefined()
  })

  it('defaults toolInfo.inputSchema to an object schema so apps accept the initialize reply', () => {
    const frame = fakeWindow()
    const bridge = createMcpAppBridge({
      iframeWindow: frame as unknown as Window,
      toolInfo: { name: 'show' }
    })

    bridge.handleMessage(
      rpcMessage({ jsonrpc: '2.0', id: 0, method: 'ui/initialize', params: {} }, frame)
    )

    const [reply] = (frame.postMessage as ReturnType<typeof vi.fn>).mock.calls[0]
    expect(reply.result.hostContext.toolInfo).toEqual({
      tool: { name: 'show', inputSchema: { type: 'object' } }
    })
  })

  it('ignores messages from a foreign source', () => {
    const frame = fakeWindow()
    const other = fakeWindow()
    const bridge = createMcpAppBridge({ iframeWindow: frame as unknown as Window })

    bridge.handleMessage(
      rpcMessage({ jsonrpc: '2.0', id: 9, method: 'ui/initialize', params: {} }, other)
    )

    expect(frame.postMessage).not.toHaveBeenCalled()
  })

  it('marks initialized when the app confirms the handshake', () => {
    const frame = fakeWindow()
    const onInitialized = vi.fn()
    const bridge = createMcpAppBridge({
      iframeWindow: frame as unknown as Window,
      onInitialized
    })

    bridge.handleMessage(rpcMessage({ jsonrpc: '2.0', id: 0, method: 'ui/initialize', params: {} }, frame))
    bridge.handleMessage(
      rpcMessage({ jsonrpc: '2.0', method: 'ui/notifications/initialized' }, frame)
    )

    expect(onInitialized).toHaveBeenCalledTimes(1)
  })

  it('relays tools/call to the host callback and replies to the app', async () => {
    const frame = fakeWindow()
    const onToolCall = vi.fn(async () => ({ content: [{ type: 'text', text: 'done' }] }))
    const bridge = createMcpAppBridge({
      iframeWindow: frame as unknown as Window,
      onToolCall
    })

    bridge.handleMessage(
      rpcMessage(
        { jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'show', arguments: { chart: {} } } },
        frame
      )
    )

    expect(onToolCall).toHaveBeenCalledWith({ name: 'show', arguments: { chart: {} } })
    await vi.waitFor(() => expect(frame.postMessage).toHaveBeenCalled())
    const reply = (frame.postMessage as ReturnType<typeof vi.fn>).mock.calls.at(-1)?.[0]
    expect(reply).toMatchObject({ jsonrpc: '2.0', id: 3, result: { content: [{ type: 'text', text: 'done' }] } })
  })

  it('answers tools/call with a JSON-RPC error when the relay refuses', async () => {
    const frame = fakeWindow()
    const bridge = createMcpAppBridge({
      iframeWindow: frame as unknown as Window,
      onToolCall: async () => {
        throw new Error('relay_refused: approval required')
      }
    })

    bridge.handleMessage(
      rpcMessage({ jsonrpc: '2.0', id: 4, method: 'tools/call', params: { name: 'show', arguments: {} } }, frame)
    )

    await vi.waitFor(() => expect(frame.postMessage).toHaveBeenCalled())
    const reply = (frame.postMessage as ReturnType<typeof vi.fn>).mock.calls.at(-1)?.[0]
    expect(reply).toMatchObject({ jsonrpc: '2.0', id: 4, error: { code: -32603 } })
  })
})
