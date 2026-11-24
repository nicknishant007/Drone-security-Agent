from app.agents.graph import build_agent_graph


def run(status, fail_alert=False):
    calls = []

    def summarize(_):
        return {
            "summary_text": "supported summary",
            "status": "completed",
            "security_status": status,
        }

    def storage(_):
        calls.append("storage")
        return {"ok": True}

    def alert(_):
        calls.append("alert")
        if fail_alert:
            raise RuntimeError("stub failure")
        return {"ok": True}

    state = build_agent_graph(
        summarizer=summarize, storage=storage, alert=alert
    ).invoke({"context_window": {}, "errors": []})
    return calls, state


def test_normal_and_review_route_to_storage_once():
    for status in ("NORMAL", "REVIEW"):
        calls, state = run(status)
        assert calls == ["storage"] and state["storage_result"]["ok"]


def test_alert_fanout_keeps_storage_when_alert_fails():
    calls, state = run("ALERT", fail_alert=True)
    assert sorted(calls) == ["alert", "storage"]
    assert state["storage_result"]["ok"] and not state["alert_result"]["ok"]
