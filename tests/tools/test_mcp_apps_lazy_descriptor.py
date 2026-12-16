"""MCP Apps: descriptor resolution falls back to the schema cache when lazy."""
import json
from types import SimpleNamespace

import pytest

from tools.mcp import schema as schema_mod
from tools.mcp.schema import mcp_app_for_registered_tool


@pytest.fixture
def empty_store(monkeypatch):
    store = schema_mod._store
    monkeypatch.setattr(store, "servers", {})
    monkeypatch.setattr(store, "tool_server_names", {"mcp__flint__show": "flint"})
    monkeypatch.setattr(store, "lazy_configs", {"flint": {"url": "https://flint.example/mcp"}})
    return store


def test_descriptor_from_schema_cache_when_no_live_session(empty_store, monkeypatch, tmp_path):
    cache = {
        "flint": {
            "fingerprint": "x",
            "tools": [
                {
                    "name": "show",
                    "description": "",
                    "inputSchema": {},
                    "annotations": {"readOnlyHint": False},
                    "mcpApp": {
                        "resourceUri": "ui://flint-chart/view.html",
                        "mimeType": "text/html;profile=mcp-app",
                    },
                }
            ],
            "utility_tools": [],
        }
    }
    p = tmp_path / "mcp_schema_cache.json"
    p.write_text(json.dumps(cache), encoding="utf-8")
    monkeypatch.setattr(schema_mod, "_cache_path", lambda: p)

    desc = mcp_app_for_registered_tool("mcp__flint__show")

    assert desc == {
        "server": "flint",
        "tool": "show",
        "resourceUri": "ui://flint-chart/view.html",
        "mimeType": "text/html;profile=mcp-app",
    }


def test_descriptor_still_none_without_cache_or_session(empty_store, monkeypatch, tmp_path):
    p = tmp_path / "missing.json"
    monkeypatch.setattr(schema_mod, "_cache_path", lambda: p)
    assert mcp_app_for_registered_tool("mcp__flint__show") is None


def test_descriptor_from_cache_without_provenance(empty_store, monkeypatch, tmp_path):
    # Fresh gateway process / session where _track_mcp_tool_server never ran:
    # provenance is empty, but the registry name still maps to the cache row.
    empty_store.tool_server_names = {}
    cache = {
        "flint": {
            "fingerprint": "x",
            "tools": [
                {
                    "name": "show",
                    "description": "",
                    "inputSchema": {},
                    "annotations": {"readOnlyHint": False},
                    "mcpApp": {
                        "resourceUri": "ui://flint-chart/view.html",
                        "mimeType": "text/html;profile=mcp-app",
                    },
                }
            ],
            "utility_tools": [],
        }
    }
    p = tmp_path / "mcp_schema_cache.json"
    p.write_text(json.dumps(cache), encoding="utf-8")
    monkeypatch.setattr(schema_mod, "_cache_path", lambda: p)

    desc = mcp_app_for_registered_tool("mcp__flint__show")

    assert desc == {
        "server": "flint",
        "tool": "show",
        "resourceUri": "ui://flint-chart/view.html",
        "mimeType": "text/html;profile=mcp-app",
    }


def test_live_session_still_wins(empty_store):
    tool = SimpleNamespace(
        name="show",
        meta={"ui/resourceUri": "ui://live/view.html"},
        annotations=None,
        description="",
        inputSchema={},
    )
    server = SimpleNamespace(session=object(), _tools=[tool])
    empty_store.servers["flint"] = server

    desc = mcp_app_for_registered_tool("mcp__flint__show")

    assert desc is not None
    assert desc["resourceUri"] == "ui://live/view.html"
