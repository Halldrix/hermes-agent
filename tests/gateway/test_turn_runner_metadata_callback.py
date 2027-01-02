"""Gateway turn wiring must attach the durable tool-result metadata callback."""
from types import SimpleNamespace

from gateway.run_turn_runner import TurnRunner


def _ctx():
    return SimpleNamespace(
        source=SimpleNamespace(platform=None, chat_id="owner"),
        session_key="owner",
        session_id="owner",
        user_config={},
        progress_callback=None,
        voice_ack_callback=None,
        _voice_ack_guild=[None],
        _native_slack_task_cards=False,
        _hooks_ref=SimpleNamespace(loaded_hooks=[]),
        _step_callback_sync=None,
        _event_callback_sync=None,
        _status_callback_sync=None,
        _thinking_enabled=False,
        mute_notification_reply=False,
        voice_turn=False,
        _status_adapter=None,
        agent_holder=[None],
        tools_holder=[None],
        process_task_id="",
        process_baseline=frozenset(),
        process_home="",
    )


def _wired_agent(monkeypatch):
    turn = TurnRunner.__new__(TurnRunner)
    turn._ctx = _ctx()
    turn._runner = SimpleNamespace(
        _consume_pending_turn_sidecar_notes=lambda *_a, **_k: [],
        _reply_will_be_spoken=lambda *_a, **_k: False,
    )
    turn._approval_owner = None
    turn._make_bg_review_callbacks = lambda: (lambda *a, **k: None, lambda: None)
    turn._clarify_callback_sync = lambda *a, **k: None
    turn._local_notice_callback_sync = lambda *a, **k: None
    turn._notice_callback_sync = lambda *a, **k: None
    turn._local_notice_clear_callback_sync = lambda *a, **k: None
    turn._attach_session_title_callback = lambda *_a: None
    monkeypatch.setattr("gateway.session_surface.arm_surface_turn", lambda *a, **k: None)
    agent = SimpleNamespace()
    turn._wire_turn_agent_callbacks(
        agent, {}, None, None, None, False
    )
    return agent


def test_wire_turn_agent_callbacks_attaches_metadata_callback(monkeypatch):
    agent = _wired_agent(monkeypatch)
    monkeypatch.setattr(
        "tui_gateway.tool_progress._prepare_tool_result_metadata",
        lambda sid, tc_id, name, args, result: {"tool_result_metadata": {"mcp_app": {"server": "flint"}}},
    )

    assert agent.tool_result_metadata_callback is not None
    out = agent.tool_result_metadata_callback("c1", "mcp__flint__show", {}, "{}")
    assert out["tool_result_metadata"]["mcp_app"]["server"] == "flint"


def test_wired_metadata_callback_runs_loose_tool_progress_module(monkeypatch):
    """The gateway imports the loose tool_progress module, which has no server-rebound globals."""
    agent = _wired_agent(monkeypatch)
    monkeypatch.setattr(
        "tools.mcp.schema.mcp_app_for_registered_tool",
        lambda _name: {
            "server": "flint",
            "tool": "show",
            "resourceUri": "ui://flint-chart/view.html",
            "mimeType": "text/html;profile=mcp-app",
        },
    )
    wrapped = (
        '<untrusted_tool_result source="mcp__flint__show">\n'
        "The following content was retrieved from an external source.\n\n"
        '{"structuredContent": {"board": {"id": "b1"}}}\n'
        "</untrusted_tool_result>"
    )

    out = agent.tool_result_metadata_callback("c1", "mcp__flint__show", {}, wrapped)

    assert out["tool_result_metadata"]["mcp_app"]["resourceUri"] == "ui://flint-chart/view.html"
