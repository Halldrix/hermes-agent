import json
from types import SimpleNamespace

import pytest

from agent import background_review as br
from agent.background_review import (
    _deliver_review_summary,
    _publish_review_summary,
    _review_detail_text,
    _review_summary_detail,
    _review_summary_text,
)


def _batch_patch_messages(old: str, new: str) -> list[dict]:
    return [
        {"role": "assistant", "tool_calls": [{"id": "call-1", "function": {
            "name": "skill_manage",
            "arguments": json.dumps({"operations": [
                {"action": "patch", "name": "demo", "old_string": old, "new_string": new}
            ]}),
        }}]},
        {"role": "tool", "tool_call_id": "call-1", "content": json.dumps({
            "success": True,
            "operations_applied": 1,
            "results": [{"name": "demo", "action": "patch", "success": True}],
        })},
    ]


def test_detail_recovers_the_patch_fragments_from_the_operation_arguments():
    detail = _review_summary_detail(_batch_patch_messages("old text", "new text"), [])
    assert "Skill 'demo' patched" in detail
    assert '"old text" → "new text"' in detail


def test_detail_is_capped_to_4000_code_points():
    operations = [
        {"action": "patch", "name": f"demo-{index}", "old_string": "a" * 80, "new_string": "b" * 80}
        for index in range(40)
    ]
    results = [
        {"name": operation["name"], "action": "patch", "success": True}
        for operation in operations
    ]
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "call-1", "function": {
            "name": "skill_manage",
            "arguments": json.dumps({"operations": operations}),
        }}]},
        {"role": "tool", "tool_call_id": "call-1", "content": json.dumps({
            "success": True,
            "operations_applied": len(results),
            "results": results,
        })},
    ]
    detail = _review_summary_detail(messages, [])
    assert len(detail) == 4000
    assert detail.endswith("…")


def test_failed_or_staged_operations_produce_no_detail():
    messages = _batch_patch_messages("a", "b")
    messages[1]["content"] = json.dumps({"success": True, "staged": True, "message": "staged"})
    assert _review_summary_detail(messages, []) == ""


def test_publish_passes_detail_to_a_modern_callback_and_keeps_legacy_callbacks_working():
    modern = []
    legacy = []
    agent = SimpleNamespace(
        _safe_print=lambda _line: None,
        background_review_callback=lambda message, *, detail="": modern.append((message, detail)),
    )
    _publish_review_summary(agent, ["Skill 'demo' patched"], "the detail")
    assert modern == [("💾 Self-improvement review: Skill 'demo' patched", "the detail")]

    agent.background_review_callback = legacy.append
    _publish_review_summary(agent, ["Skill 'demo' patched"], "the detail")
    assert legacy == ["💾 Self-improvement review: Skill 'demo' patched"]


def test_deliver_without_detail_does_not_need_a_keyword_capable_callback():
    seen = []
    _deliver_review_summary(seen.append, "message", "")
    assert seen == ["message"]


def test_summary_text_uses_the_last_marker_line():
    text = "Done.\nSUMMARY: first\nmore prose\nSUMMARY:  Second   line  "
    assert _review_summary_text(text) == "Second line"


def test_summary_text_rejects_empty_or_missing_marker():
    assert _review_summary_text("SUMMARY:   \n") == ""
    assert _review_summary_text("Nothing to save.") == ""


def test_summary_text_caps_to_4000_code_points():
    summary = _review_summary_text("SUMMARY: " + "á" * 4500)
    assert len(summary) == 4000
    assert summary.endswith("…")


def test_detail_prefers_model_summary_and_falls_back():
    messages = _batch_patch_messages("old text", "new text")
    assert _review_detail_text("SUMMARY: Resumen del modelo", messages, []) == "Resumen del modelo"

    fallback = _review_detail_text("", messages, [])
    assert fallback == br._review_summary_detail(messages, [])
    assert "Skill 'demo' patched" in fallback


@pytest.mark.parametrize(
    ("result", "expected"),
    [({"final_response": "SUMMARY: Hola", "messages": []}, "SUMMARY: Hola"), ("nope", "")],
)
def test_run_review_fork_captures_final_response_and_appends_instruction(monkeypatch, result, expected):
    seen = {"calls": 0}

    class FakeReviewAgent:
        _review_attended = False
        _session_messages = []

        def run_conversation(self, **kwargs):
            seen["calls"] += 1
            seen["kwargs"] = kwargs
            return result

        def release_clients(self):
            pass

    monkeypatch.setattr(br, "build_cache_parity_fork", lambda *a, **k: (FakeReviewAgent(), None, False))
    monkeypatch.setattr(br, "_review_tool_whitelist", lambda *a, **k: (set(), set()))
    monkeypatch.setattr(br, "_track_review_fork", lambda *a, **k: None)
    monkeypatch.setattr(br, "_snapshot_review_usage", lambda *a, **k: {})
    monkeypatch.setattr(br, "_record_review_usage_to_parent", lambda *a, **k: None)
    monkeypatch.setattr(br, "_release_fork_clients", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.plugins.set_thread_tool_whitelist", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.plugins.clear_thread_tool_whitelist", lambda *a, **k: None)

    st = br._ReviewForkState()
    br._run_review_fork(SimpleNamespace(), [], "prompt", None, None, st)

    assert seen["calls"] == 1
    assert br._REVIEW_SUMMARY_INSTRUCTION in seen["kwargs"]["user_message"]
    assert st.review_final_response == expected


def test_summary_instruction_uses_the_reviewed_conversation_language():
    assert "conversation above" in br._REVIEW_SUMMARY_INSTRUCTION