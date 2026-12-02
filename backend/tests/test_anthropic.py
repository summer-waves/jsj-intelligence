"""The Claude client keeps token counts. The web call is faked, so nothing here costs money."""

import json

import pytest

from app.llm import anthropic_api
from app.llm.anthropic_api import AnthropicClient
from app.llm.base import LLMError


class FakeHTTP:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def fake_urlopen(payload):
    return lambda req, timeout=0: FakeHTTP(payload)


def test_text_and_usage(monkeypatch):
    payload = {"content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": " Hello [1]. "}],
               "usage": {"input_tokens": 1500, "output_tokens": 90}}
    monkeypatch.setattr(anthropic_api.urllib.request, "urlopen", fake_urlopen(payload))
    llm = AnthropicClient("key", "claude-haiku-5-5")
    assert llm.generate("s", "p") == "Hello [1]."
    assert llm.last_usage == {"input_tokens": 1500, "output_tokens": 90}


def test_missing_usage_is_not_an_error(monkeypatch):
    monkeypatch.setattr(anthropic_api.urllib.request, "urlopen", fake_urlopen({"content": [{"type": "text", "text": "ok"}]}))
    llm = AnthropicClient("key", "m")
    assert llm.generate("s", "p") == "ok" and llm.last_usage["input_tokens"] is None


def test_no_text_is_an_error(monkeypatch):
    monkeypatch.setattr(anthropic_api.urllib.request, "urlopen", fake_urlopen({"content": [{"type": "thinking"}]}))
    with pytest.raises(LLMError):
        AnthropicClient("key", "m").generate("s", "p")
