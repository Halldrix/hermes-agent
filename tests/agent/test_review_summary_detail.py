import json
from types import SimpleNamespace

from agent.background_review import (
    _deliver_review_summary,
    _publish_review_summary,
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


def test_detail_is_capped_to_300_code_points():
    operations = [
        {"action": "patch", "name": f"demo-{index}", "old_string": "a" * 80, "new_string": "b" * 80}
        for index in range(8)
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
    assert len(detail) == 300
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


def test_summary_text_caps_to_300_code_points():
    summary = _review_summary_text("SUMMARY: " + "á" * 350)
    assert len(summary) == 300
    assert summary.endswith("…")