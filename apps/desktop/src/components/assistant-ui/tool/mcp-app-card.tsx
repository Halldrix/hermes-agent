'use client'

import { type ReactNode, useEffect, useRef, useState } from 'react'

import { SandboxedFrame } from '@/components/ui/sandboxed-frame'
import {
  createMcpAppBridge,
  MCP_APP_HANDSHAKE_TIMEOUT_MS,
  mcpAppDataUrl,
  type McpAppDescriptor,
  type McpAppResource
} from '@/lib/mcp-apps'
import { requestGatewayForActiveRoute } from '@/store/active-route-request'
import { activeGatewayProfileKey } from '@/store/gateway'

export type McpAppFetchResource = (descriptor: McpAppDescriptor) => Promise<McpAppResource>

// Route through the ACTIVE connection: the gateway socket may be a remote/secondary
// connection (e.g. a tunneled backend) while this machine's local backend is primary.
// requestGatewayForProfile would resolve by profile name to the primary gateway.
const defaultFetchResource: McpAppFetchResource = async descriptor => {
  return requestGatewayForActiveRoute<McpAppResource>(activeGatewayProfileKey(), 'mcp.apps.fetch_resource', {
    name: descriptor.server,
    uri: descriptor.resourceUri
  })
}

export type McpAppCallTool = (params: {
  server: string
  tool: string
  arguments: Record<string, unknown>
}) => Promise<Record<string, unknown>>

const defaultCallTool: McpAppCallTool = async params => {
  const reply = await requestGatewayForActiveRoute<{ result: Record<string, unknown> }>(
    activeGatewayProfileKey(),
    'mcp.apps.call_tool',
    { name: params.server, tool: params.tool, arguments: params.arguments }
  )
  return reply.result
}

interface McpAppCardProps {
  args?: Record<string, unknown>
  callTool?: McpAppCallTool
  children?: ReactNode
  descriptor: McpAppDescriptor
  fetchResource?: McpAppFetchResource
  onModelContext?: (payload: { content?: unknown; structuredContent?: unknown }) => void
  result: Record<string, unknown>
}

/**
 * One MCP App instance for a completed tool call. Any failure (fetch, handshake
 * timeout, error) degrades to `children` — the exact JSON view the row renders
 * today — so an app can never strand the transcript on a spinner or an error box.
 */
export function McpAppCard({
  args = {},
  callTool,
  children,
  descriptor,
  fetchResource,
  onModelContext,
  result
}: McpAppCardProps) {
  const [resource, setResource] = useState<McpAppResource | null>(null)
  const [failed, setFailed] = useState(false)
  const [height, setHeight] = useState(420)
  const frameRef = useRef<HTMLIFrameElement | null>(null)

  useEffect(() => {
    let cancelled = false
    const fetchFn = fetchResource ?? defaultFetchResource
    fetchFn(descriptor)
      .then(fetched => {
        if (!cancelled) {setResource(fetched)}
      })
      .catch(() => {
        if (!cancelled) {setFailed(true)}
      })
    return () => {
      cancelled = true
    }
  }, [descriptor.server, descriptor.resourceUri, fetchResource])

  useEffect(() => {
    if (!resource) {return}

    let sent = false
    const timer = window.setTimeout(() => setFailed(true), MCP_APP_HANDSHAKE_TIMEOUT_MS)
    const bridge = createMcpAppBridge({
      iframeWindow: frameRef.current?.contentWindow as Window,
      toolInfo: { name: descriptor.tool },
      hostContext: {
        theme: 'light',
        displayMode: 'inline',
        availableDisplayModes: ['inline'],
        locale: navigator.language || undefined,
        timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone
      },
      onInitialized: () => {
        window.clearTimeout(timer)
        if (sent) {return}
        sent = true
        bridge.sendToolInput(args)
        bridge.sendToolResult(result)
      },
      onModelContext,
      onToolCall: async params =>
        (callTool ?? defaultCallTool)({
          server: descriptor.server,
          tool: params.name,
          arguments: params.arguments ?? {}
        }),
      onSizeChanged: size => {
        if (size.height > 0) {
          setHeight(Math.min(1200, Math.max(120, Math.ceil(size.height))))
        }
      },
      onError: () => setFailed(true)
    })

    const onMessage = (event: MessageEvent) => bridge.handleMessage(event)
    window.addEventListener('message', onMessage)

    return () => {
      window.clearTimeout(timer)
      window.removeEventListener('message', onMessage)
      bridge.dispose()
    }
    // args/result are the completed call's immutable inputs; refetching the
    // bridge per render would re-handshake a settled card.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resource, descriptor.tool, onModelContext])

  if (failed || !resource) {
    return <>{children}</>
  }

  return (
    <div className="overflow-hidden rounded-xl border border-border" style={{ height }}>
      <SandboxedFrame
        ref={(node: HTMLIFrameElement | null) => {
          frameRef.current = node
        }}
        src={mcpAppDataUrl(resource.html)}
        style={{ height: '100%', width: '100%' }}
        title={`${descriptor.server} ${descriptor.tool}`}
      />
    </div>
  )
}
