"""
limits.py - spending protections that live in the app itself.

    SlidingWindowLimiter   how many questions one visitor may ask (for example 5 per minute and 30 per day)
    DailyCap               how many questions the whole site answers per day (UTC)

Both keep their counts in memory. That is enough for this project because the cloud service is limited to
ONE running copy. Two honest limits of that design: the counts start again from zero whenever the service
restarts, and they would not be shared if a second copy were ever started. The hard cost limits live in
Google Cloud (one copy at most, a budget alert); these limits are the polite first line of defence.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from datetime import date, datetime, timezone


class SlidingWindowLimiter:
    """Allows at most `limit` requests per `seconds` for each visitor, for every (limit, seconds) rule."""

    def __init__(self, rules, clock=time.monotonic, max_keys=5000):
        self.rules = [(int(limit), float(seconds)) for limit, seconds in rules if limit and limit > 0]
        self._clock = clock
        self._max_keys = max_keys
        self._events: dict[str, deque] = {}
        self._lock = threading.Lock()

    def check(self, key):
        """Returns None if the request is allowed (and counts it), or the number of seconds to wait."""
        if not self.rules:
            return None
        now = self._clock()
        longest = max(seconds for _, seconds in self.rules)
        with self._lock:
            events = self._events.setdefault(key, deque())
            while events and now - events[0] >= longest:
                events.popleft()
            wait = 0.0
            for limit, seconds in self.rules:
                inside = [t for t in events if now - t < seconds]
                if len(inside) >= limit:
                    wait = max(wait, inside[0] + seconds - now)
            if wait > 0:
                return max(1, math.ceil(wait))
            events.append(now)
            self._forget_old_visitors(now, longest)
            return None

    def _forget_old_visitors(self, now, longest):
        """Keeps memory bounded: a flood of different visitors cannot grow the table without limit."""
        if len(self._events) <= self._max_keys:
            return
        for k in [k for k, ev in self._events.items() if not ev or now - ev[-1] >= longest]:
            del self._events[k]
        while len(self._events) > self._max_keys:  # still too many: drop the oldest-added visitors
            del self._events[next(iter(self._events))]


class DailyCap:
    """At most `limit` questions per UTC day for the whole site. A limit of 0 or less switches the cap off."""

    def __init__(self, limit, today=None):
        self.limit = int(limit)
        self._today = today or (lambda: datetime.now(timezone.utc).date())
        self._day: date | None = None
        self._count = 0
        self._lock = threading.Lock()

    def try_take(self):
        if self.limit <= 0:
            return True
        with self._lock:
            today = self._today()
            if today != self._day:
                self._day, self._count = today, 0
            if self._count >= self.limit:
                return False
            self._count += 1
            return True
