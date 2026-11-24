from app.agents.graph import summarize_window


class FakeOllama:
    def __init__(self, value):
        self.value = value

    def generate(self, **kwargs):
        return {"response": self.value}


def window():
    return {
        "frame_count": 2,
        "video_start_offset_ms": 0,
        "video_end_offset_ms": 2000,
        "object_statistics": {"person": 1},
        "track_summaries": [
            {"track_id": 5, "first_offset_ms": 100, "last_offset_ms": 1200}
        ],
        "vlm_captions": [{"offset_ms": 500}],
        "alert_information": [],
    }


def test_structured_summary_and_evidence_are_validated():
    output = summarize_window(
        window(),
        FakeOllama(
            '{"summary":"Person appeared.","suggested_status":"ALERT","risk_level":"high","evidence":[{"track_id":5,"offset_ms":500},{"track_id":999,"offset_ms":500},{"track_id":5,"offset_ms":1800}]}'
        ),
    )
    assert output["security_status"] == "REVIEW"
    assert output["evidence"] == [{"track_id": 5, "offset_ms": 500}]


def test_invalid_json_is_recorded_and_critical_rule_survives_model_failure():
    data = window()
    data["alert_information"] = [
        {"severity": "critical", "event_type": "restricted_zone_presence"}
    ]
    output = summarize_window(data, FakeOllama("not json"))
    assert output["status"] == "fallback"
    assert output["security_status"] == "ALERT"
    assert "error" in output
