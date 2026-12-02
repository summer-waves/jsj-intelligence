import pytest

from app.limits import DailyCap, SlidingWindowLimiter


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_per_minute_limit_blocks_then_recovers():
    clock = Clock()
    lim = SlidingWindowLimiter([(2, 60)], clock=clock)
    assert lim.check("a") is None and lim.check("a") is None
    wait = lim.check("a")
    assert wait is not None and 1 <= wait <= 60
    clock.now += 61
    assert lim.check("a") is None


def test_visitors_are_counted_separately():
    lim = SlidingWindowLimiter([(1, 60)], clock=Clock())
    assert lim.check("a") is None
    assert lim.check("a") is not None
    assert lim.check("b") is None


def test_daily_rule_applies_even_when_minute_rule_is_fine():
    clock = Clock()
    lim = SlidingWindowLimiter([(100, 60), (3, 86400)], clock=clock)
    for _ in range(3):
        assert lim.check("a") is None
        clock.now += 120
    assert lim.check("a") is not None


def test_zero_limit_switches_a_rule_off():
    lim = SlidingWindowLimiter([(0, 60), (0, 86400)], clock=Clock())
    assert all(lim.check("a") is None for _ in range(50))


def test_memory_stays_bounded():
    clock = Clock()
    lim = SlidingWindowLimiter([(5, 60)], clock=clock, max_keys=10)
    for i in range(100):
        lim.check(f"visitor-{i}")
    assert len(lim._events) <= 10


def test_daily_cap_resets_each_day():
    day = {"d": 1}
    cap = DailyCap(2, today=lambda: day["d"])
    assert cap.try_take() and cap.try_take()
    assert not cap.try_take()
    day["d"] = 2
    assert cap.try_take()


def test_daily_cap_zero_is_off():
    cap = DailyCap(0)
    assert all(cap.try_take() for _ in range(1000))


# ---- through the API
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402

ANSWER = "According to the NCCIH pages in the library, yoga is generally safe [1]."


def test_api_returns_429_with_a_friendly_message(make_service, monkeypatch):
    monkeypatch.setenv("JSJ_RATE_PER_MINUTE", "2")
    with TestClient(create_app(make_service(ANSWER))) as client:
        assert client.post("/ask", json={"question": "Is yoga safe?"}).status_code == 200
        assert client.post("/ask", json={"question": "Is yoga safe?"}).status_code == 200
        r = client.post("/ask", json={"question": "Is yoga safe?"})
        assert r.status_code == 429
        assert "wait" in r.json()["detail"] and int(r.headers["retry-after"]) >= 1


def test_api_daily_cap(make_service, monkeypatch):
    monkeypatch.setenv("JSJ_DAILY_LIMIT", "1")
    monkeypatch.setenv("JSJ_RATE_PER_MINUTE", "0")
    with TestClient(create_app(make_service(ANSWER))) as client:
        assert client.post("/ask", json={"question": "Is yoga safe?"}).status_code == 200
        r = client.post("/ask", json={"question": "Is yoga safe?"})
        assert r.status_code == 429 and "daily" in r.json()["detail"]


def test_invalid_questions_do_not_use_up_the_allowance(make_service, monkeypatch):
    monkeypatch.setenv("JSJ_RATE_PER_MINUTE", "1")
    with TestClient(create_app(make_service(ANSWER))) as client:
        for _ in range(5):
            assert client.post("/ask", json={"question": "hi"}).status_code == 422
        assert client.post("/ask", json={"question": "Is yoga safe?"}).status_code == 200


def test_behind_proxy_uses_last_address_and_ignores_spoofed_ones(make_service, monkeypatch):
    monkeypatch.setenv("JSJ_RATE_PER_MINUTE", "1")
    monkeypatch.setenv("JSJ_BEHIND_PROXY", "1")
    with TestClient(create_app(make_service(ANSWER))) as client:
        ask = lambda xff: client.post("/ask", json={"question": "Is yoga safe?"}, headers={"X-Forwarded-For": xff})  # noqa: E731
        assert ask("1.1.1.1, 9.9.9.9").status_code == 200
        assert ask("2.2.2.2, 9.9.9.9").status_code == 429   # same real address, different spoofed prefix
        assert ask("1.1.1.1, 8.8.8.8").status_code == 200   # a different real address
