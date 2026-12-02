"""
service.py - the whole question-to-answer flow in one place.

    question -> retrieve chunks -> build prompt -> ask the model -> run the safety guards -> AskResponse

It prints nothing and knows nothing about web servers, so it can be tested directly and reused by the API.
"""

from __future__ import annotations

import time

from .rag.retrieval import build_retriever, load_chunks
from . import smalltalk
from .safety import guards
from .safety.profiles import EMERGENCY_NOTE, REFUSAL_PHRASE, get_profile
from .schemas import AskResponse, Notices, Source, Timings


def excerpt(text, n):
    """The first n words of a passage. The API never returns a whole chunk."""
    words = text.split()
    return " ".join(words[:n]) + (" ..." if len(words) > n else "")


def build_prompt(question, results):
    sources = []
    for n, r in enumerate(results, start=1):
        sources.append(f"[{n}] ({r['title']})\n{r['text']}")
    return "SOURCES:\n\n" + "\n\n".join(sources) + f"\n\nQUESTION: {question}"


class AssistantService:
    def __init__(self, settings, retriever, retrieval_method, llm, profile, chunk_count):
        self.settings = settings
        self.retriever = retriever
        self.retrieval_method = retrieval_method
        self.llm = llm
        self.profile = profile
        self.chunk_count = chunk_count

    def _without_model(self, question, text, *, refused, is_smalltalk, retrieval_ms=0):
        """A finished response that never called the model (a greeting, or a question nothing in the library resembles)."""
        emergency, health = guards.question_flags(question)  # an emergency keyword is still flagged
        return AskResponse(
            question=question, answer=text, refused=refused, withheld_reason=None,
            citations_used=[], invalid_citations=[], uncited_sentences=[], sources=[],
            notices=Notices(
                safety=self.profile.safety_note,
                health=self.profile.health_note if health else None,
                emergency=EMERGENCY_NOTE if emergency else None,
            ),
            model=self.llm.name, retrieval=self.retrieval_method, library_mode=self.settings.library_mode,
            timings=Timings(retrieval_ms=retrieval_ms, generation_ms=0, total_ms=retrieval_ms),
            smalltalk=is_smalltalk, skipped_model=True,
        )

    def answer(self, question) -> AskResponse:
        t0 = time.perf_counter()
        if self.profile.smalltalk_reply and smalltalk.is_smalltalk(question):
            return self._without_model(question, self.profile.smalltalk_reply, refused=False, is_smalltalk=True)
        results = self.retriever.search(question, self.settings.top_k)
        t1 = time.perf_counter()
        if self.settings.min_relevance > 0:
            dense = [r["dense"] for r in results if r.get("dense") is not None]
            if dense and max(dense) < self.settings.min_relevance:  # nothing in the library resembles the question
                return self._without_model(question, self.profile.display(REFUSAL_PHRASE), refused=True,
                                           is_smalltalk=False, retrieval_ms=round((t1 - t0) * 1000))
        raw_answer = self.llm.generate(self.profile.system_rules, build_prompt(question, results))
        t2 = time.perf_counter()

        g = guards.apply_guards(raw_answer, len(results), self.profile.claim_pattern)
        emergency, health = guards.question_flags(question)

        # Like the original page: when the model refused, no sources are shown.
        sources = []
        if not g.refused:
            for n, r in enumerate(results, start=1):
                sources.append(Source(
                    number=n, chunk_id=r["chunk_id"], doc_id=r["doc_id"], title=r["title"], url=r["url"],
                    excerpt=excerpt(r["text"], self.settings.excerpt_words),
                    score=r["score"], cited=n in g.used,
                ))

        return AskResponse(
            question=question,
            answer=self.profile.display(g.answer),
            refused=g.refused,
            withheld_reason=self.profile.display(g.withheld) if g.withheld else None,
            citations_used=g.used,
            invalid_citations=g.invalid,
            uncited_sentences=g.uncited,
            sources=sources,
            notices=Notices(
                safety=self.profile.safety_note,
                health=self.profile.health_note if health else None,
                emergency=EMERGENCY_NOTE if emergency else None,
            ),
            model=self.llm.name,
            retrieval=self.retrieval_method,
            library_mode=self.settings.library_mode,
            timings=Timings(
                retrieval_ms=round((t1 - t0) * 1000),
                generation_ms=round((t2 - t1) * 1000),
                total_ms=round((t2 - t0) * 1000),
            ),
        )


def build_service(settings, llm=None) -> AssistantService:
    """Load the library, build the search, pick the model. Runs once when the server starts."""
    from .llm.factory import create_llm

    chunks = load_chunks(settings.chunks_path)
    retriever, method = build_retriever(chunks, settings)
    return AssistantService(
        settings=settings, retriever=retriever, retrieval_method=method,
        llm=llm or create_llm(settings), profile=get_profile(settings.library_mode),
        chunk_count=len(chunks),
    )
