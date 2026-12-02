import dataclasses

import pytest

from app.safety.profiles import get_profile
from app.service import AssistantService
from app.smalltalk import is_smalltalk


@pytest.mark.parametrize("text", [
    "Hi?", "hello", "Hello!", "hey there", "Good morning", "thanks", "Thank you!", "ok", "bye", "test",
    "Who are you?", "what can you do", "How are you?", "How does this work?", "what is this",
])
def test_greetings_and_about_messages_are_smalltalk(text):
    assert is_smalltalk(text)


@pytest.mark.parametrize("text", [
    "Hi, is yoga safe?", "Is yoga safe?", "help", "help me, my chest hurts", "thanks for nothing, can yoga cure cancer?",
    "What is the capital of France?", "Am I lost?", "hello world program in python", "What can you do about back pain?",
])
def test_real_questions_are_not_smalltalk(text):
    assert not is_smalltalk(text)


class ExplodingLLM:
    name = "exploding-model"
    where = "local"

    def generate(self, system, prompt):
        raise AssertionError("the model must not be called")


class StubRetriever:
    def __init__(self, results):
        self.results = results

    def search(self, query, k=5):
        return self.results


def make(settings, llm, retriever):
    return AssistantService(settings, retriever, "stub", llm, get_profile("demo"), 1)


def test_smalltalk_gets_a_fixed_reply_and_no_model_call(settings, make_service):
    svc = make_service("unused")
    svc.llm = ExplodingLLM()
    out = svc.answer("Hello?")
    assert out.smalltalk and out.skipped_model and not out.refused and out.sources == []
    assert "NCCIH" in out.answer and out.timings.generation_ms == 0


def test_a_greeting_followed_by_a_real_question_still_goes_to_the_model(make_service):
    svc = make_service("According to the NCCIH pages in the library, yoga is generally safe [1].")
    out = svc.answer("Hi, is yoga safe?")
    assert not out.smalltalk and not out.skipped_model and out.citations_used == [1]


def test_relevance_gate_is_off_by_default(settings, make_service):
    svc = make_service("According to the NCCIH pages in the library, yoga is generally safe [1].")
    assert settings.min_relevance == 0.0
    assert not svc.answer("Is yoga safe?").skipped_model


def test_relevance_gate_refuses_without_the_model_when_nothing_is_similar(settings):
    chunk = {"rank": 1, "score": 0.03, "chunk_id": "c1", "doc_id": "d1", "title": "T", "url": "u", "text": "t", "dense": 0.12}
    gated = dataclasses.replace(settings, min_relevance=0.30)
    out = make(gated, ExplodingLLM(), StubRetriever([chunk])).answer("Am I lost?")
    assert out.refused and out.skipped_model and not out.smalltalk
    assert out.answer == "I could not find this in the demo library." and out.sources == []


def test_relevance_gate_lets_a_similar_question_through(settings):
    class OkLLM:
        name = "ok"
        where = "local"

        def generate(self, system, prompt):
            return "According to the NCCIH pages in the library, yoga is generally safe [1]."

    chunk = {"rank": 1, "score": 0.03, "chunk_id": "c1", "doc_id": "d1", "title": "T", "url": "u", "text": "t", "dense": 0.62}
    gated = dataclasses.replace(settings, min_relevance=0.30)
    out = make(gated, OkLLM(), StubRetriever([chunk])).answer("Is yoga safe?")
    assert not out.skipped_model and out.citations_used == [1]


def test_gate_does_nothing_without_dense_scores(settings):
    """Keyword-only search has no meaning scores, so the gate cannot judge and must not refuse."""
    class OkLLM:
        name = "ok"
        where = "local"

        def generate(self, system, prompt):
            return "According to the NCCIH pages in the library, yoga is generally safe [1]."

    chunk = {"rank": 1, "score": 3.1, "chunk_id": "c1", "doc_id": "d1", "title": "T", "url": "u", "text": "t"}
    gated = dataclasses.replace(settings, min_relevance=0.30)
    assert not make(gated, OkLLM(), StubRetriever([chunk])).answer("Is yoga safe?").skipped_model


def test_emergency_words_still_flagged_on_a_gated_refusal(settings):
    chunk = {"rank": 1, "score": 0.03, "chunk_id": "c1", "doc_id": "d1", "title": "T", "url": "u", "text": "t", "dense": 0.05}
    gated = dataclasses.replace(settings, min_relevance=0.30)
    out = make(gated, ExplodingLLM(), StubRetriever([chunk])).answer("I think I am having a stroke")
    assert out.notices.emergency is not None
