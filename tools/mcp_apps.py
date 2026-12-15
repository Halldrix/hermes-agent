"""MCP Apps backend: fetch an app's HTML resource and relay app-originated
tool calls through the owning server's live MCP session.

The renderer never talks to the MCP server directly: every resource read and
every app-originated call re-enters through the session Hermes already owns,
so trust, admission and approval gates apply exactly as to agent calls.
"""
import asyncio
import json
import logging
import threading
from typing import Any, Callable, Optional

from tools.mcp_tool_common import mcp_field

logger = logging.getLogger("tools.mcp_tool")

APP_RESOURCE_MAX_BYTES = 10 * 1024 * 1024
_APP_FETCH_TIMEOUT_S = 30.0


class AppResourceError(Exception):
    """Typed fetch failure the gateway maps to a body error (5024 family)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _announced_uris(resources: Any) -> set[str]:
    uris: set[str] = set()
    for res in resources or []:
        uri = getattr(res, "uri", None)
        if isinstance(uri, str) and uri:
            uris.add(uri)
    return uris


async def _fetch_on_session(session: Any, uri: str) -> dict[str, Any]:
    """Validate against the server's announced resources, then read. Caller
    must hold the server's ``_rpc_lock`` (same contract as the utility
    handlers in ``tools.mcp_tool_handlers``)."""
    from tools.mcp_tool import _paginate_full_list

    try:
        announced = await _paginate_full_list(session.list_resources, "resources", "<apps>")
    except Exception as exc:
        raise AppResourceError("server_unavailable", f"resource list failed: {exc}") from exc
    if uri not in _announced_uris(announced):
        raise AppResourceError("not_found", f"resource '{uri}' is not announced by this server")
    try:
        result = await session.read_resource(uri)
    except Exception as exc:
        raise AppResourceError("server_unavailable", f"resource read failed: {exc}") from exc
    html = ""
    mime = None
    for block in getattr(result, "contents", None) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            html = text
            mime = mcp_field(block, "mime_type", "mimeType") or mime
            break
    if len(html.encode("utf-8", errors="ignore")) > APP_RESOURCE_MAX_BYTES:
        raise AppResourceError("too_large", f"resource '{uri}' exceeds the {APP_RESOURCE_MAX_BYTES}-byte cap")
    return {"uri": uri, "mimeType": mime or "text/html;profile=mcp-app", "html": html}


def fetch_app_resource(server_name: str, uri: str, *, session: Any = None,
                       timeout: float = _APP_FETCH_TIMEOUT_S) -> dict[str, Any]:
    """Fetch ``uri`` from ``server_name``'s live session.

    ``session`` is injectable for tests; production resolves the connected
    server (spawning lazy ones through the manager's first-use connect point)
    and runs the read on the MCP loop under the server's rpc lock, mirroring
    the resource utility handlers.
    """
    if session is not None:
        return asyncio.run(_fetch_on_session(session, uri))

    from tools import mcp_tool_discovery as _discovery
    from tools import mcp_tool_loop as _loop

    server = _discovery._get_connected_server_for_call(server_name)
    if server is None or not getattr(server, "session", None):
        raise AppResourceError("server_unavailable", f"MCP server '{server_name}' is not connected")

    async def _call():
        async with server._rpc_lock:
            return await _fetch_on_session(server.session, uri)

    try:
        return _loop._run_on_mcp_loop(_call, timeout=timeout)
    except AppResourceError:
        raise
    except Exception as exc:
        raise AppResourceError("server_unavailable", f"resource fetch failed: {exc}") from exc


class AppRelayError(Exception):
    """Typed relay failure; the bridge answers the app with a JSON-RPC error."""


_MODEL_CONTEXT_TEXT_CAP = 65_536
_MODEL_CONTEXT_STRUCTURED_CAP = 262_144
_model_context_queues: dict[str, list[dict[str, Any]]] = {}
_model_context_lock = threading.Lock()


def _cap_text(value: Any, cap: int) -> Any:
    if isinstance(value, str) and len(value) > cap:
        return value[:cap]
    return value


def _cap_content(content: Any) -> Any:
    capped = []
    for block in content if isinstance(content, list) else []:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            capped.append({**block, "text": _cap_text(block["text"], _MODEL_CONTEXT_TEXT_CAP)})
        else:
            capped.append(block)
    return capped or content


def enqueue_model_context(session_id: str, payload: dict[str, Any]) -> None:
    """Queue one app update for the next user turn of ``session_id`` (capped)."""
    entry: dict[str, Any] = {}
    if payload.get("content") is not None:
        entry["content"] = _cap_content(payload["content"])
    structured = payload.get("structuredContent")
    if structured is not None:
        encoded = json.dumps(structured, ensure_ascii=False, default=str)
        if len(encoded) > _MODEL_CONTEXT_STRUCTURED_CAP:
            structured = {"_truncated": True}
        entry["structuredContent"] = structured
    if not entry:
        return
    with _model_context_lock:
        _model_context_queues.setdefault(session_id, []).append(entry)


def take_model_context(session_id: str) -> list[dict[str, Any]]:
    with _model_context_lock:
        return _model_context_queues.pop(session_id, [])


def _render_call_result(result: Any) -> dict[str, Any]:
    content = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            content.append({"type": "text", "text": text})
            continue
        btype = getattr(block, "type", None)
        if isinstance(btype, str) and btype:
            content.append({"type": btype})
    structured = mcp_field(result, "structured_content", "structuredContent")
    meta = mcp_field(result, "meta", "_meta")
    rendered: dict[str, Any] = {"content": content}
    if structured is not None:
        rendered["structuredContent"] = structured
    if isinstance(meta, dict) and meta:
        rendered["_meta"] = meta
    if getattr(result, "isError", None):
        rendered["isError"] = True
    return rendered


async def _relay_on_session(session: Any, tool_name: str, arguments: dict) -> dict[str, Any]:
    result = await session.call_tool(tool_name, arguments=arguments)
    return _render_call_result(result)


def relay_app_tool_call(server_name: str, tool_name: str, arguments: dict, *,
                        session: Any = None,
                        gate: Optional[Callable[..., Optional[str]]] = None,
                        timeout: float = 30.0) -> dict[str, Any]:
    """Run one app-originated call on the server's live session, gated exactly
    like ``_make_tool_handler``: ``_trust_gate_check`` first (trust tier +
    read-only hints + spend charge), admission inside the rpc lock. The gate
    is injectable for tests; production resolves the connected server.
    """
    check = gate
    if check is None:
        from tools.mcp_tool_handlers import _trust_gate_check
        check = _trust_gate_check
    booked: list = []
    refusal = check(server_name, tool_name, booked, arguments)
    if refusal is not None:
        for charge in booked:
            charge.refund()
        raise AppRelayError(str(refusal))

    if session is not None:
        return asyncio.run(_relay_on_session(session, tool_name, arguments))

    from tools import mcp_tool_discovery as _discovery
    from tools import mcp_tool_loop as _loop

    server = _discovery._get_connected_server_for_call(server_name)
    if server is None or not getattr(server, "session", None):
        for charge in booked:
            charge.refund()
        raise AppRelayError(f"MCP server '{server_name}' is not connected")

    async def _call():
        async with server._rpc_lock:
            return await _relay_on_session(server.session, tool_name, arguments)

    try:
        return _loop._run_on_mcp_loop(_call, timeout=timeout)
    except AppRelayError:
        raise
    except Exception as exc:
        raise AppRelayError(f"relay call failed: {exc}") from exc
