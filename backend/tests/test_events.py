import io
import json
from types import SimpleNamespace

import pytest

from app.events import EventLogger, question_fields, result_fields


def lines(buf):
    return [json.loads(x) for x in buf.getvalue().splitlines()]


def test_disabled_logger_writes_nothing():
    buf = io.StringIO()
    EventLogger(False, stream=buf).log(outcome="answered")
    assert buf.getvalue() == ""


def test_each_event_is_one_json_line_with_cloud_logging_fields():
    buf = io.StringIO()
    EventLogger(True, stream=buf).log(outcome="answered", total_ms=5)
    rec = lines(buf)[0]
    assert rec["event"] == "ask" and rec["severity"] == "INFO" and rec["outcome"] == "answered" and rec["total_ms"] == 5


def test_visitor_fingerprint_is_stable_per_day_and_differs_between_visitors():
    day = {"d": "2026-12-01"}
    log = EventLogger(True, salt="s", today=lambda: day["d"])
    a1, a2, b = log.visitor_id("1.2.3.4"), log.visitor_id("1.2.3.4"), log.visitor_id("5.6.7.8")
    assert a1 == a2 and a1 != b and len(a1) == 12 and "1.2.3.4" not in a1
    day["d"] = "2026-12-02"
    assert log.visitor_id("1.2.3.4") != a1          # cannot be followed across days


def test_fingerprint_changes_with_the_secret():
    assert EventLogger(True, salt="one").visitor_id("x") != EventLogger(True, salt="two").visitor_id("x")


def test_question_fields_do_not_contain_the_question():
    f = question_fields("Is yoga safe for my back pain?")
    assert f == {"question_chars": 30, "question_words": 7}


def make_result(**over):
    base = dict(
        refused=False, withheld_reason=None, citations_used=[1, 2], invalid_citations=[], uncited_sentences=[],
        notices=SimpleNamespace(emergency=None, health="note"),
        sources=[SimpleNamespace(doc_id="demo_003", title="Yoga: Effectiveness and Safety")],
        model="m", library_mode="demo", timings=SimpleNamespace(retrieval_ms=10, generation_ms=20, total_ms=30),
    )
    base.update(over)
    return SimpleNamespace(**base)


def test_result_fields_outcomes():
    assert result_fields(make_result())["outcome"] == "answered"
    assert result_fields(make_result(refused=True, sources=[]))["outcome"] == "refused"
    assert result_fields(make_result(refused=True, withheld_reason="x"))["outcome"] == "withheld"
    f = result_fields(make_result())
    assert f["citations_used"] == 2 and f["health_notice"] is True and f["emergency_notice"] is False
    assert f["top_source_title"] == "Yoga: Effectiveness and Safety" and f["total_ms"] == 30
    assert result_fields(make_result(refused=True, sources=[]))["top_source_title"] is None


# ---- through the API
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402

ANSWER = "According to the NCCIH pages in the library, yoga is generally safe [1]."


def test_api_logs_an_event_without_the_question(make_service, monkeypatch, capsys):
    monkeypatch.setenv("JSJ_EVENT_LOG", "1")
    with TestClient(create_app(make_service(ANSWER))) as client:
        assert client.post("/ask", json={"question": "Is yoga safe?"}).status_code == 200
    out = capsys.readouterr().out
    events = [json.loads(x) for x in out.splitlines() if x.startswith("{")]
    assert len(events) == 1 and events[0]["outcome"] == "answered" and events[0]["question_chars"] == 13
    assert "Is yoga safe?" not in out and "testclient" not in out


def test_api_logs_rate_limited_events(make_service, monkeypatch, capsys):
    monkeypatch.setenv("JSJ_EVENT_LOG", "1")
    monkeypatch.setenv("JSJ_RATE_PER_MINUTE", "1")
    with TestClient(create_app(make_service(ANSWER))) as client:
        client.post("/ask", json={"question": "Is yoga safe?"})
        assert client.post("/ask", json={"question": "Is yoga safe?"}).status_code == 429
    outcomes = [json.loads(x)["outcome"] for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    assert outcomes == ["answered", "rate_limited"]


def test_api_logs_nothing_by_default(make_service, monkeypatch, capsys):
    monkeypatch.delenv("JSJ_EVENT_LOG", raising=False)
    with TestClient(create_app(make_service(ANSWER))) as client:
        client.post("/ask", json={"question": "Is yoga safe?"})
    assert not [x for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
