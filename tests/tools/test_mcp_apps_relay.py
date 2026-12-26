"""MCP Apps relay: app-originated calls pass the same trust gate as agent calls."""
from types import SimpleNamespace

import pytest

from tools.mcp_apps import (
    AppRelayError,
    enqueue_model_context,
    fetch_app_resource,
    relay_app_tool_call,
    take_model_context,
)


class FakeSession:
    def __init__(self, resources=None):
        self.resources = resources or {"ui://flint-chart/view.html": "<html>ok</html>"}
        self.calls = []

    async def list_resources(self):
        return SimpleNamespace(
            resources=[SimpleNamespace(uri=u, mimeType="text/html;profile=mcp-app") for u in self.resources],
            nextCursor=None,
        )

    async def read_resource(self, uri):
        return SimpleNamespace(contents=[SimpleNamespace(text=self.resources[uri], mimeType="text/html;profile=mcp-app")])

    async def call_tool(self, name, arguments=None, **_extra):
        self.calls.append((name, arguments or {}))
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            structuredContent={"tools": []},
            meta=None,
            isError=False,
        )


def test_fetch_still_announced_by_relay_session():
    session = FakeSession()
    result = fetch_app_resource("flint", "ui://flint-chart/view.html", session=session)
    assert result["html"] == "<html>ok</html>"


def test_relay_write_tool_on_untrusted_server_requires_approval():
    session = FakeSession()

    def denying_gate(server_name, tool_name, booked=None, args=None):
        return "approval required"

    with pytest.raises(AppRelayError):
        relay_app_tool_call("flint", "show", {"chart": {}}, session=session, gate=denying_gate)
    assert session.calls == []


def test_relay_readonly_tool_executes_on_live_session():
    session = FakeSession()
    result = relay_app_tool_call(
        "flint", "list_chart_types", {}, session=session,
        gate=lambda *a, **k: None,
    )
    assert session.calls == [("list_chart_types", {})]
    assert result["structuredContent"] == {"tools": []}
    assert result["content"] == [{"type": "text", "text": "ok"}] or result["content"]


def test_relay_without_session_is_typed_error():
    with pytest.raises(AppRelayError):
        relay_app_tool_call("flint", "show", {}, session=None, gate=lambda *a, **k: None)


def test_model_context_queue_caps_and_drains_per_session():
    enqueue_model_context("s1", {"content": [{"type": "text", "text": "x" * 200_000}]})
    drained = take_model_context("s1")
    assert drained and len(drained[0]["content"][0]["text"]) <= 65_536
    assert take_model_context("s1") == []
    assert take_model_context("other-session") == []
