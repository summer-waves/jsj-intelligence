"""
smalltalk.py - recognises greetings and "what can you do?" messages.

Such messages are answered with a fixed, friendly reply and the model is not called. Without this, a message like
"Hi?" still makes the search return five stress-related passages, and the model then summarises them: a long answer
to a question nobody asked. Only complete, short messages match, so a real question that merely starts with a
greeting ("Hi, is yoga safe?") goes through the normal pipeline.
"""

from __future__ import annotations

import re

_GREETING = r"(?:hi|hello|hey|hiya|howdy|yo|greetings|good\s+(?:morning|afternoon|evening|day)|test(?:ing)?|ping)"
_CLOSING = r"(?:thanks|thank\s+you|thx|ty|ok(?:ay)?|cool|great|nice|got\s+it|bye|goodbye|see\s+you)"
_SMALLTALK = re.compile(
    rf"^\s*(?:{_GREETING}|{_CLOSING})(?:\s+(?:there|again|everyone|so\s+much|a\s+lot))?\s*[!?.,]*\s*$", re.I)
_ABOUT = re.compile(
    r"^\s*(?:who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|what\s+do\s+you\s+do|how\s+do\s+you\s+work|"
    r"how\s+does\s+this\s+work|how\s+are\s+you(?:\s+doing)?|what\s+is\s+this)\s*[!?.]*\s*$", re.I)


def is_smalltalk(question):
    return bool(_SMALLTALK.match(question) or _ABOUT.match(question))
