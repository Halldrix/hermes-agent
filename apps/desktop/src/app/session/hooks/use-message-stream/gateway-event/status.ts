import { isSessionNotOwnedError } from '@/app/session/hooks/use-prompt-actions/utils'
import { runtimeTranslations, translateNow } from '@/i18n'
import { textPart } from '@/lib/chat-messages'
import { coerceGatewayText } from '@/lib/chat-runtime'
import type { ErrorSurface } from '@/lib/error-surface'
import { errorCardText } from '@/lib/error-surface-copy'
import { isProviderSetupErrorCode, isProviderSetupErrorMessage } from '@/lib/provider-setup-errors'
import { type AgentNoticePayload, clearAgentNotice, nativeNoticeInput, showAgentNotice } from '@/store/agent-notices'
import { clearSettledClarifyRequest } from '@/store/clarify'
import { reconcileSessionCompacting, setSessionCompacting, takeCompressDeferred } from '@/store/compaction'
import { refreshBackgroundProcesses } from '@/store/composer-status'
import { applyGoalStatusText } from '@/store/goals'
import { dispatchNativeNotification } from '@/store/native-notifications'
import { isDiskFullErrorMessage, notify, notifyError } from '@/store/notifications'
import { requestDesktopOnboarding } from '@/store/onboarding'
import { flashPetActivity, setPetActivity } from '@/store/pet'
import { clearAllPrompts } from '@/store/prompts'
import { setTurnStartedAt } from '@/store/session'
import { clearActiveSessionTodos } from '@/store/todos'

import type { GatewayEventContext } from './types'

// The /review row shows the FULL saved payload (content + fields), so the cap
// must fit a real memory instead of truncating it mid-sentence.
const REVIEW_DETAIL_MAX_CHARS = 4000

/** The frame's identity: the backend stamps `(replay_epoch, seq)` once per event
 *  before its fan-out, so a second copy of the SAME frame (another socket's late
 *  replay, a redelivery) keys the same while a new event with identical text
 *  keys differently. Null for an unstamped frame. No `:` in it: the thread's
 *  group signature splits rows on `:`. */
function reviewFrameKey(event: GatewayEventContext['event']): null | string {
  const { replayEpoch, replay_epoch, seq } = event as { replayEpoch?: unknown; replay_epoch?: unknown; seq?: unknown }

  return typeof seq === 'number' && Number.isFinite(seq) ? `${replay_epoch ?? replayEpoch ?? 'seq'}-${seq}` : null
}

/** Short stable key for a notice's text (FNV-1a), so a reused id resolves to
 *  the same row every time. */
function reviewTextKey(text: string): string {
  let hash = 0x811c9dc5

  for (let i = 0; i < text.length; i++) {
    hash = Math.imul(hash ^ text.charCodeAt(i), 0x01000193)
  }

  return (hash >>> 0).toString(36)
}

/** Lifecycle text that announces the session left its selected model for a fallback. */
export function isFallbackSwitchStatus(kind: string | undefined, text: string): boolean {
  if (kind === 'fallback') {
    return Boolean(text.trim())
  }

  return /model fallback|provider fallback|switched to fallback|switching to fallback/i.test(text)
}

/** The toast for a gateway `error`, raised only when the card can't fully say it: a session off
 *  screen, or a bare error (no recovered code) whose card copy is generic — the server's own
 *  sentence is often the fix (e.g. which process holds a lock). On screen, a recovered code's
 *  card already explains it (one event, one surface). The stable id collapses the same error
 *  from multiple threads into one toast. For a recovered code the message is the card's glossed sentence with the raw gateway text as the
 *  dimmed detail; otherwise the server copy is the message and there is no detail to repeat.
 *  No Retry action: assistant-ui's reload is per-thread, and for the codes recovered here a
 *  retry would fail identically anyway. */
function toastGatewayError(
  errorMessage: string,
  surface: ErrorSurface | null,
  toastMessage: string,
  onScreen: boolean
): void {
  if (onScreen && surface) {
    return
  }

  if (surface?.code === 'disk_full') {
    notifyError(new Error(errorMessage), translateNow('notifications.errors.diskFull'))

    return
  }

  notify({
    detail: surface ? errorMessage : undefined,
    id: `gateway-error:${errorMessage}`,
    kind: 'error',
    message: toastMessage,
    title: translateNow('assistant.thread.errorToastTitle')
  })
}

/** status.update / review.summary / notification.show / notification.clear /
 *  error — the status-and-notice tail of the dispatcher. */
export function handleStatusEvent(ctx: GatewayEventContext): boolean {
  const { deps, event, payload, sessionId, isActiveEvent, occurredAt } = ctx

  const {
    compactedTurnRef,
    failAssistantMessage,
    flushQueuedDeltas,
    hydrateFromStoredSession,
    queryClient,
    sessionStateByRuntimeIdRef,
    updateSessionState
  } = deps

  if (event.type === 'status.update') {
    // `compacting`/`compacted` is auto-compaction's pair. Manual /compress
    // pins `compressing` and always clears it with `ready` (the `finally` in
    // methods_session._compress_live). Both spellings drive the same phase —
    // the TUI has matched the pair since createGatewayEventHandler.ts:904;
    // without `compressing` the desktop showed no progress for /compress.
    if (sessionId && (payload?.kind === 'compacting' || payload?.kind === 'compressing')) {
      setSessionCompacting(sessionId, true)
      compactedTurnRef.current.add(sessionId)
    } else if (sessionId && (payload?.kind === 'compacted' || payload?.kind === 'ready')) {
      reconcileSessionCompacting(sessionId, 'terminal')
      compactedTurnRef.current.delete(sessionId)

      // That same `pending` reply returned before the compress handler could
      // render the summary or flip its "still running in the background"
      // toast, so this edge is the only completion the client ever sees.
      // Without announcing it a deferred /compress finishes in silence: the
      // corner toast merely expires and the transcript changes underneath the
      // user with no acknowledgement it ever ran.
      const deferredCompress = takeCompressDeferred(sessionId)

      const completionText =
        coerceGatewayText(payload?.text).trim() || translateNow('notifications.compressDeferredDone')

      if (deferredCompress) {
        // Reuse the id the compress handler notified under, so this replaces
        // the pending toast in place instead of stacking a second one.
        notify({
          durationMs: 5_000,
          id: `session-compress:${sessionId}`,
          kind: 'success',
          message: completionText
        })
      }

      const announceDeferredCompress = () => {
        if (!deferredCompress) {
          return
        }

        flushQueuedDeltas(sessionId)
        updateSessionState(sessionId, state => ({
          ...state,
          messages: [
            ...state.messages,
            {
              id: `compress-complete-${occurredAt ?? Date.now()}`,
              role: 'system',
              parts: [textPart(completionText, occurredAt)],
              timestamp: occurredAt
            }
          ]
        }))
      }

      // A compress that finished with no live turn (manual /compress whose
      // RPC answered `pending` because the compute host outlived the wait,
      // #97948) has no turn-end hydrate to refresh the transcript — the
      // summarized bubbles would stay on screen forever. Mid-turn compaction
      // still defers to the turn's own settle path. The notice is appended
      // only after that hydrate resolves: it replaces the transcript wholesale
      // and would otherwise drop the line we just added.
      const state = sessionStateByRuntimeIdRef.current.get(sessionId)

      if (isActiveEvent && state && !state.busy && !state.awaitingResponse && !state.streamId) {
        void hydrateFromStoredSession(3, state.storedSessionId, sessionId).then(announceDeferredCompress)
      } else {
        announceDeferredCompress()
      }
    } else if (sessionId && payload?.kind === 'process') {
      // The gateway's notification poller announces background process
      // completions / watch matches here — re-sync the status stack.
      void refreshBackgroundProcesses(sessionId)
    } else if (sessionId && payload?.kind === 'goal') {
      applyGoalStatusText(sessionId, coerceGatewayText(payload?.text))
    } else if (sessionId && isFallbackSwitchStatus(payload?.kind, coerceGatewayText(payload?.text))) {
      // A provider/model switch is durable: the TUI paints it on the status rail, but Desktop
      // used to swallow every non-compaction status.update, so the reply came from a different
      // model with no indication.
      const text = coerceGatewayText(payload?.text).trim()

      flushQueuedDeltas(sessionId)
      updateSessionState(sessionId, state => ({
        ...state,
        messages: [
          ...state.messages,
          {
            id: `fallback-switch-${occurredAt}`,
            role: 'system',
            parts: [textPart(text, occurredAt)],
            timestamp: occurredAt
          }
        ]
      }))
    }

    return true
  }

  if (event.type === 'btw.complete') {
    // prompt.btw answers a side question and emits this on the originating
    // session. Persistent transcript line, matching the TUI's `[btw "q"]`
    // — without it Desktop only ever showed the acknowledgement (#99065).
    const text = coerceGatewayText(payload?.text).trim()

    if (text && sessionId) {
      const taskId = String(payload?.task_id ?? '').trim()
      const question = coerceGatewayText(payload?.question).trim()
      const header = `[btw${question ? ` "${question}"` : ''}${taskId ? ` (${taskId})` : ''}]`

      flushQueuedDeltas(sessionId)
      updateSessionState(sessionId, state => ({
        ...state,
        messages: [
          ...state.messages,
          {
            id: `btw-complete-${taskId || Date.now()}`,
            role: 'system',
            parts: [textPart(`${header}\n${text}`, occurredAt)],
            timestamp: occurredAt
          }
        ]
      }))
    }

    return true
  }

  if (event.type === 'review.summary') {
    // Self-improvement background review saved something to memory/skills
    // and emitted a persistent summary (Python formats it as
    // "💾 Self-improvement review: …"). The CLI prints this via
    // prompt_toolkit and the Ink TUI renders it as a system line; the
    // desktop has neither, so without this handler the skill/memory
    // change happens silently. Surface it as a persistent system message
    // in the transcript so the user is always informed — it must not be a
    // transient toast that can be missed.
    //
    // Typed here with the `review:` marker (same convention as `steer:` /
    // `slash:`) so SystemMessage can paint it as the memory-write row it
    // is instead of sniffing the backend's prose. The leading 💾 goes with
    // it — the row draws its own glyph.
    const text = coerceGatewayText(payload?.text)
      .trim()
      .replace(/^[^\p{L}\p{N}]+/u, '')

    const reviewDetail = Array.from(coerceGatewayText(payload?.detail).trim())
      .slice(0, REVIEW_DETAIL_MAX_CHARS)
      .join('')

    if (text && sessionId) {
      // One row per review event, however many times that frame reaches the
      // renderer. Keyed by the frame's `(replay_epoch, seq)` when stamped;
      // unstamped copies dedupe on the row text instead of the clock, so a
      // redelivery never stacks a second identical row.
      const rowText = `review:${text}`
      const baseId = `review-summary-${reviewFrameKey(event) ?? `h-${reviewTextKey(rowText)}`}`

      flushQueuedDeltas(sessionId)
      updateSessionState(sessionId, state => {
        if (state.messages.some(m => m.id === baseId)) {
          return state
        }

        return {
          ...state,
          messages: [
            ...state.messages,
            {
              id: baseId,
              role: 'system' as const,
              parts: [textPart(rowText, occurredAt)],
              timestamp: occurredAt,
              ...(reviewDetail ? { reviewDetail } : {})
            }
          ]
        }
      })
    }

    return true
  }

  if (event.type === 'background.complete') {
    // prompt.background RPC (the TUI's /background path) reports the finished
    // background turn here; the event carries the originating session id, so
    // the result lands in the conversation that started the task. Persistent
    // transcript line (not a toast), mirroring the TUI's `[bg <task_id>]`
    // system line — without it the completion was indistinguishable from a
    // lost task (#97635).
    const text = coerceGatewayText(payload?.text).trim()

    if (text && sessionId) {
      const taskId = String(payload?.task_id ?? '').trim()

      flushQueuedDeltas(sessionId)
      updateSessionState(sessionId, state => ({
        ...state,
        messages: [
          ...state.messages,
          {
            id: `background-complete-${taskId || Date.now()}`,
            role: 'system',
            parts: [textPart(taskId ? `[bg ${taskId}]\n${text}` : text, occurredAt)],
            timestamp: occurredAt
          }
        ]
      }))
    }

    return true
  }

  if (event.type === 'notification.show') {
    // Driver-agnostic agent notice (credits usage/grant/depleted/restored
    // from `agent/credits_tracker.py`). The Ink TUI renders these in its
    // status bar; the desktop renders them as toasts. The notice key doubles
    // as the toast id, so the escalating 50→75→90 credits line replaces in
    // place instead of stacking. Account-wide signal — shown regardless of
    // which session is focused.
    const notice = event.payload as AgentNoticePayload | undefined

    showAgentNotice(notice)

    // The urgent pair (access paused / restored) also breaks through as a
    // native OS notification when Hermes is backgrounded; dispatch is gated
    // by the user's notification prefs + backgrounded check.
    const native = nativeNoticeInput(notice, translateNow('notifications.native.creditsTitle'))

    if (native) {
      dispatchNativeNotification(native)
    }

    // A credits crossing moves the account balance. Settings → Billing polls
    // `billing.state` every 30s; nudge it so the page reflects the crossing
    // immediately instead of up to 30s late.
    if (notice?.key?.startsWith('credits.')) {
      void queryClient.invalidateQueries({ queryKey: ['billing', 'state'] })
    }

    return true
  }

  if (event.type === 'notification.clear') {
    // Key-matched dismissal (e.g. credits restored clears the depleted
    // notice). notify() keys the toast by the notice key, so this maps
    // straight to dismissNotification(key).
    clearAgentNotice((event.payload as AgentNoticePayload | undefined)?.key)

    return true
  }

  if (event.type === 'error') {
    const errorMessage = payload?.message || 'Hermes reported an error'

    // The gateway's own verdict when it sent one (agent init with no usable provider), else the
    // sentence: a blank install must reach onboarding, not a toast it cannot act on.
    const looksLikeProviderSetup = isProviderSetupErrorCode(payload?.code) || isProviderSetupErrorMessage(errorMessage)

    // The gateway's `error` event carries no error_surface (prompt_turn.py
    // emits it for pre-turn refusals). Recover the two codes it CAN mean from
    // the text so the card and toast get the same plain copy + button gating
    // as a classified turn: a live-owner refusal (SESSION_NOT_OWNED, #106217)
    // is deterministic — Retry hits the same wall, only a new chat helps —
    // and disk-full is a machine problem, not a provider one.
    const surface: ErrorSurface | null = isSessionNotOwnedError(new Error(errorMessage))
      ? { code: 'SESSION_NOT_OWNED', layer: 'gateway', retryable: false }
      : isDiskFullErrorMessage(errorMessage)
        ? { code: 'disk_full', layer: 'disk', retryable: false }
        : null

    // When a code was recovered, the glossed card sentence explains it better
    // than the raw refusal. When none was, the server's own text IS the plain
    // copy (tui_gateway/user_messages.py writes actionable sentences for
    // pre-turn failures — agent init, resume, cancelled-before-ready), and
    // burying it under a generic "couldn't finish" gloss would hide the one
    // instruction the user needs.
    const card = surface ? errorCardText(runtimeTranslations().assistant.thread, surface) : null
    const toastMessage = card ? `${card.title}. ${card.body}` : errorMessage

    // A turn that errors out has also ended — drop any open blocking prompt
    // for this session so an approval/sudo/secret overlay can't linger past
    // the failed turn (same intent as the message.complete clear).
    if (sessionId) {
      clearAllPrompts(sessionId)
      clearSettledClarifyRequest(sessionId)
      clearActiveSessionTodos(sessionId)
      reconcileSessionCompacting(sessionId, 'terminal')
      compactedTurnRef.current.delete(sessionId)
    }

    if (isActiveEvent) {
      setPetActivity({ reasoning: false, toolRunning: false })
      flashPetActivity({ error: true })
    }

    dispatchNativeNotification({
      body: toastMessage,
      kind: 'turnError',
      sessionId,
      title: translateNow('notifications.native.turnErrorTitle')
    })

    if (looksLikeProviderSetup) {
      requestDesktopOnboarding(errorMessage)
    } else {
      toastGatewayError(errorMessage, surface, toastMessage, isActiveEvent)
    }

    if (sessionId) {
      flushQueuedDeltas(sessionId)
      failAssistantMessage(sessionId, errorMessage, occurredAt, surface)
    }

    if (isActiveEvent) {
      setTurnStartedAt(null)
    }

    return true
  }

  return false
}
