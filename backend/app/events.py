"""
events.py - one structured log line per question, so usage can be analysed later in BigQuery.

Privacy by design:
  * The question text is NEVER written. Only its length, which outcome it got, which source page the
    search ranked first, timings and safety flags.
  * The visitor is a short fingerprint made from the visitor's address, the UTC date and a secret that is
    created fresh every time the server starts. It cannot be turned back into an address, and it cannot be
    followed from one day to the next. It exists only to count how many different visitors used the site.

On Google Cloud, a line printed as JSON becomes a structured log entry. A log sink copies those entries into
a BigQuery table (see the Phase 6 instructions). Locally the lines are switched off unless JSJ_EVENT_LOG=1.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sys
from datetime import datetime, timezone


class EventLogger:
    def __init__(self, enabled, stream=None, salt=None, today=None):
        self.enabled = bool(enabled)
        self._stream = stream if stream is not None else sys.stdout
        self._salt = salt or secrets.token_hex(16)
        self._today = today or (lambda: datetime.now(timezone.utc).date().isoformat())

    def visitor_id(self, key):
        digest = hashlib.sha256(f"{self._salt}:{self._today()}:{key}".encode("utf-8")).hexdigest()
        return digest[:12]

    def log(self, **fields):
        if not self.enabled:
            return
        record = {"severity": "INFO", "message": "ask_event", "event": "ask", **fields}
        self._stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._stream.flush()


def question_fields(question):
    """Facts about the question that do not reveal it."""
    return {"question_chars": len(question), "question_words": len(question.split())}


def result_fields(result):
    """Facts about a finished answer. Nothing here repeats the question or the answer text."""
    if getattr(result, "smalltalk", False):
        outcome = "smalltalk"         # a greeting: fixed reply, no model call
    elif result.withheld_reason:
        outcome = "withheld"          # a safety check replaced the model's answer
    elif result.refused:
        outcome = "refused"           # the library does not contain the answer
    else:
        outcome = "answered"
    top = result.sources[0] if result.sources else None
    return {
        "outcome": outcome,
        "citations_used": len(result.citations_used),
        "invalid_citations": len(result.invalid_citations),
        "uncited_sentences": len(result.uncited_sentences),
        "skipped_model": bool(getattr(result, "skipped_model", False)),
        "emergency_notice": result.notices.emergency is not None,
        "health_notice": result.notices.health is not None,
        "top_source_doc": top.doc_id if top else None,
        "top_source_title": top.title if top else None,
        "model": result.model,
        "library_mode": result.library_mode,
        "retrieval_ms": result.timings.retrieval_ms,
        "generation_ms": result.timings.generation_ms,
        "total_ms": result.timings.total_ms,
    }
