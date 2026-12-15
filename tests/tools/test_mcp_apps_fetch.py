"""MCP Apps: resource fetch is bounded to the owning server's announced resources."""
from types import SimpleNamespace

import pytest

from tools.mcp_apps import AppResourceError, fetch_app_resource


class FakeSession:
    """Minimal live-session double: announces resources and serves their text."""

    def __init__(self, resources):
        self.resources = resources  # uri -> text

    async def list_resources(self):
        return SimpleNamespace(
            resources=[SimpleNamespace(uri=u, name=u, mimeType="text/html;profile=mcp-app") for u in self.resources],
            nextCursor=None,
        )

    async def read_resource(self, uri):
        return SimpleNamespace(contents=[SimpleNamespace(text=self.resources[uri], mimeType="text/html;profile=mcp-app")])


def test_fetch_rejects_unannounced_uri():
    session = FakeSession({"ui://flint-chart/view.html": "<html>ok</html>"})
    with pytest.raises(AppResourceError) as exc:
        fetch_app_resource("flint", "ui://evil.example/x.html", session=session)
    assert exc.value.code == "not_found"


def test_fetch_caps_oversized_html():
    session = FakeSession({"ui://big/view.html": "x" * (11 * 1024 * 1024)})
    with pytest.raises(AppResourceError) as exc:
        fetch_app_resource("flint", "ui://big/view.html", session=session)
    assert exc.value.code == "too_large"


def test_fetch_returns_announced_html():
    session = FakeSession({"ui://flint-chart/view.html": "<html>flint</html>"})
    result = fetch_app_resource("flint", "ui://flint-chart/view.html", session=session)
    assert result == {"uri": "ui://flint-chart/view.html",
                      "mimeType": "text/html;profile=mcp-app",
                      "html": "<html>flint</html>"}


def test_fetch_without_live_session_is_unavailable():
    with pytest.raises(AppResourceError) as exc:
        fetch_app_resource("flint", "ui://flint-chart/view.html", session=None)
    assert exc.value.code == "server_unavailable"
