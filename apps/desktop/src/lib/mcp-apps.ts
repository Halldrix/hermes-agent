/**
 * MCP Apps (ext-apps) host bridge.
 *
 * The app inside the sandboxed iframe is the RPC *caller* for `ui/initialize`;
 * the host replies, then pushes `ui/notifications/tool-input` (params.arguments)
 * and `ui/notifications/tool-result` (params is the CallToolResult itself).
 * The SDK on the app side validates both with zod and silently drops malformed
 * envelopes, so the shapes here are exact, not approximate (proven in spike D).
 *
 * Source identity, not origin, is the trust check: sandboxed frames have an
 * opaque origin (`null`), so only `event.source === iframeWindow` is accepted.
 */

export interface McpAppDescriptor {
  server: string
  tool: string
  resourceUri: string
  mimeType: string
}

export interface McpAppResource {
  uri: string
  mimeType: string
  html: string
}

export type McpAppMessage = Record<string, unknown>

export interface McpAppHostContext {
  theme?: 'light' | 'dark'
  locale?: string
  timeZone?: string
  displayMode?: string
  availableDisplayModes?: string[]
  containerDimensions?: { width?: number; height?: number; maxWidth?: number; maxHeight?: number }
  toolInfo?: { tool: { name: string; inputSchema?: Record<string, unknown> } }
}

export interface McpAppBridgeOptions {
  iframeWindow: Window
  toolInfo?: { name: string; inputSchema?: Record<string, unknown> }
  hostContext?: McpAppHostContext
  onInitialized?: () => void
  onModelContext?: (payload: { content?: unknown; structuredContent?: unknown }) => void
  onToolCall?: (params: { name: string; arguments?: Record<string, unknown> }) => Promise<unknown>
  onMessage?: (params: { role?: string; content?: unknown }) => void
  onDownloadFile?: (params: McpAppMessage) => void
  onSizeChanged?: (size: { width: number; height: number }) => void
  onError?: (error: Error) => void
}

export interface McpAppBridge {
  handleMessage: (event: MessageEvent) => void
  sendToolInput: (args: Record<string, unknown>) => void
  sendToolResult: (result: Record<string, unknown>) => void
  sendToolInputPartial: (args: Record<string, unknown>) => void
  setHostContext: (partial: McpAppHostContext) => void
  dispose: () => void
}

export const MCP_APP_PROTOCOL_VERSION = '2026-01-26'
export const MCP_APP_HANDSHAKE_TIMEOUT_MS = 8000

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

export function createMcpAppBridge(options: McpAppBridgeOptions): McpAppBridge {
  const { iframeWindow } = options
  let disposed = false
  let hostContext: McpAppHostContext = { ...options.hostContext }
  if (options.toolInfo && !hostContext.toolInfo) {
    hostContext = {
      ...hostContext,
      toolInfo: {
        tool: {
          name: options.toolInfo.name,
          // The app validates the initialize reply with zod; a toolInfo without a
          // concrete inputSchema makes it silently ignore the whole reply.
          inputSchema: options.toolInfo.inputSchema ?? { type: 'object' }
        }
      }
    }
  }

  const post = (message: McpAppMessage) => {
    if (disposed) {return}
    iframeWindow.postMessage(message, '*')
  }

  const notify = (method: string, params?: McpAppMessage) => {
    post(params === undefined ? { jsonrpc: '2.0', method } : { jsonrpc: '2.0', method, params })
  }

  const reply = (id: unknown, result: unknown) => {
    post({ jsonrpc: '2.0', id, result })
  }

  const replyError = (id: unknown, code: number, message: string) => {
    post({ jsonrpc: '2.0', id, error: { code, message } })
  }

  const handleMessage = (event: MessageEvent) => {
    if (disposed) {return}
    if (event.source !== iframeWindow) {return}
    const data = event.data as McpAppMessage | null
    if (!isRecord(data) || data.jsonrpc !== '2.0') {return}

    const method = typeof data.method === 'string' ? data.method : undefined
    const id = data.id

    switch (method) {
      case 'ui/initialize': {
        if (id === undefined || id === null) {return}
        reply(id, {
          protocolVersion: MCP_APP_PROTOCOL_VERSION,
          hostInfo: { name: 'hermes', version: '1' },
          hostCapabilities: { tools: {}, resources: {}, serverTools: {} },
          hostContext
        })
        return
      }
      case 'ui/notifications/initialized': {
        options.onInitialized?.()
        return
      }
      case 'ui/notifications/size-changed': {
        const params = isRecord(data.params) ? data.params : {}
        const width = typeof params.width === 'number' ? params.width : 0
        const height = typeof params.height === 'number' ? params.height : 0
        if (width > 0 || height > 0) {
          options.onSizeChanged?.({ width, height })
        }
        return
      }
      case 'ui/update-model-context': {
        const params = isRecord(data.params) ? data.params : {}
        options.onModelContext?.({
          content: params.content,
          structuredContent: params.structuredContent
        })
        return
      }
      case 'ui/message': {
        const params = isRecord(data.params) ? data.params : {}
        options.onMessage?.({
          role: typeof params.role === 'string' ? params.role : undefined,
          content: params.content
        })
        if (id !== undefined && id !== null) {reply(id, {})}
        return
      }
      case 'ui/download-file': {
        const params = isRecord(data.params) ? data.params : {}
        options.onDownloadFile?.(params)
        if (id !== undefined && id !== null) {reply(id, {})}
        return
      }
      case 'tools/call': {
        if (id === undefined || id === null) {return}
        const params = isRecord(data.params) ? data.params : {}
        const name = typeof params.name === 'string' ? params.name : ''
        const args = isRecord(params.arguments) ? params.arguments : {}
        if (!options.onToolCall) {
          replyError(id, -32601, 'tools/call is not available in this host')
          return
        }
        void options
          .onToolCall({ name, arguments: args })
          .then(result => reply(id, result))
          .catch((error: unknown) => {
            replyError(id, -32603, error instanceof Error ? error.message : String(error))
          })
        return
      }
      case 'ping': {
        if (id !== undefined && id !== null) {reply(id, {})}
        return
      }
      default: {
        if (id !== undefined && id !== null && method !== undefined) {
          replyError(id, -32601, `unsupported method: ${method}`)
        }
      }
    }
  }

  return {
    handleMessage,
    sendToolInput: (args: Record<string, unknown>) => {
      notify('ui/notifications/tool-input', { arguments: args })
    },
    sendToolInputPartial: (args: Record<string, unknown>) => {
      notify('ui/notifications/tool-input-partial', { arguments: args })
    },
    sendToolResult: (result: Record<string, unknown>) => {
      notify('ui/notifications/tool-result', result)
    },
    setHostContext: (partial: McpAppHostContext) => {
      hostContext = { ...hostContext, ...partial }
      notify('ui/notifications/host-context-changed', hostContext as McpAppMessage)
    },
    dispose: () => {
      disposed = true
    }
  }
}

/** data: URL for an app document. Re-served through the gateway guest shell in
 * the Webapp browser host (see SandboxedFrame); direct navigation in Electron. */
export function mcpAppDataUrl(html: string): string {
  return `data:text/html;charset=utf-8,${encodeURIComponent(html)}`
}
