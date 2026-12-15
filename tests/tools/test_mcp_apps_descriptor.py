"""MCP Apps: tool _meta descriptor survives discovery and the schema cache."""
from types import SimpleNamespace

from tools.mcp_tool_schema import mcp_app_descriptor


def test_descriptor_from_ui_resource_uri():
    tool = SimpleNamespace(name="show", meta={"ui/resourceUri": "ui://flint-chart/view.html"})
    assert mcp_app_descriptor(tool) == {"resourceUri": "ui://flint-chart/view.html",
                                        "mimeType": "text/html;profile=mcp-app"}


def test_descriptor_from_openai_output_template():
    tool = SimpleNamespace(name="show", meta={"openai/outputTemplate": "ui://x/view.html"})
    assert mcp_app_descriptor(tool)["resourceUri"] == "ui://x/view.html"


def test_no_descriptor_without_app_meta():
    assert mcp_app_descriptor(SimpleNamespace(name="show", meta={})) is None
    assert mcp_app_descriptor(SimpleNamespace(name="show")) is None


def test_descriptor_accepts_dict_tool_and_meta_attr():
    tool = {"name": "show", "_meta": {"ui/resourceUri": "ui://dict/view.html"}}
    assert mcp_app_descriptor(tool)["resourceUri"] == "ui://dict/view.html"
