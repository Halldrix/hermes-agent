"""Tool-complete payloads carry the MCP App descriptor for Desktop/Webapp."""
import json
from types import SimpleNamespace

import pytest

from gateway.run_turn_progress import _tool_complete_payload
from tools import mcp_tool as core
from tools.mcp_tool_scope import _resolve_server_key

REAL_SHOW_RESULT = json.dumps({
    "result": "The chart is on screen in a new card.",
    "structuredContent": {"flint": {"board": {"id": "chart-x", "kind": "chart", "charts": []}}},
    "_meta": {"flint": {"board": {"id": "chart-x", "kind": "chart", "charts": []}}},
})


@pytest.fixture
def flint_store(monkeypatch):
    monkeypatch.setattr(core, "_servers", {})
    monkeypatch.setattr(core, "_mcp_tool_server_names", {})
    return core


def _seed(core, tool):
    key = _resolve_server_key("flint")
    with core._lock:
        core._servers[key] = SimpleNamespace(name="flint", session=object(), _tools=[tool])
        core._mcp_tool_server_names[f"mcp__flint__{tool.name}"] = "flint"


def _tool(name, meta):
    return SimpleNamespace(name=name, meta=meta, annotations=None, description="", inputSchema={})


def test_tool_complete_carries_mcp_app_descriptor(flint_store):
    _seed(flint_store, _tool("show", {"ui/resourceUri": "ui://flint-chart/view.html"}))
    payload = _tool_complete_payload("c1", "mcp__flint__show", {}, REAL_SHOW_RESULT)
    assert payload["mcp_app"]["resourceUri"] == "ui://flint-chart/view.html"
    assert payload["mcp_app"]["server"] == "flint"
    assert payload["mcp_app"]["tool"] == "show"
    assert payload["mcp_app"]["mimeType"] == "text/html;profile=mcp-app"


def test_tool_complete_without_app_has_no_key():
    payload = _tool_complete_payload("c2", "terminal", {}, "ok")
    assert "mcp_app" not in payload


def test_tool_complete_mcp_tool_without_descriptor_has_no_key(flint_store):
    _seed(flint_store, _tool("list_chart_types", {}))
    payload = _tool_complete_payload("c3", "mcp__flint__list_chart_types", {}, REAL_SHOW_RESULT)
    assert "mcp_app" not in payload
