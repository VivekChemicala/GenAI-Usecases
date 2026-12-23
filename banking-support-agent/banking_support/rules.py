"""Keyword classifier used when no LLM is available. It is also the evaluation baseline."""

from __future__ import annotations

import re

from banking_support.models import Classification
from banking_support.text_utils import extract_ticket_numbers

_NEGATIVE = re.compile(
    r"\b(still (?:hasn['’]?t|haven['’]?t|not|waiting|pending|no)|not (?:happy|working|received|resolved|arrived)|"
    r"never (?:arrived|received|got)|unhappy|disappoint\w*|frustrat\w*|terrible|awful|worst|horrible|"
    r"unacceptable|angry|annoy\w*|ridiculous|rude|useless|fail(?:s|ed|ing)?|declined|wrong(?:ly)?|"
    r"incorrect\w*|broken|crash\w*|charged twice|double charged|complain\w*|delay\w*|lost|missing|error|"
    r"poor|slow|locked out|can['’]?t|cannot|won['’]?t|doesn['’]?t|didn['’]?t|hasn['’]?t|haven['’]?t)\b",
    re.IGNORECASE,
)
_POSITIVE = re.compile(
    r"\b(thank(?:s| you)?|great|excellent|awesome|amazing|love|loved|happy|appreciate\w*|helpful|"
    r"wonderful|fantastic|perfect|smooth\w*|impressed|brilliant|pleased|kudos|well done)\b",
    re.IGNORECASE,
)
_STATUS_REQUEST = re.compile(
    r"\b(status|check|track|update|progress|look up|where is|what['’]?s happening|any news)\b"
    # A question about whether a ticket is resolved, such as "Is ticket 412076 fixed?".
    r"|\b(?:is|are|was|has|have|will|did|can|could)\s+"
    r"(?=[^.?!]*\b(?:resolved?|fix(?:ed)?|closed?|sort(?:ed)?|completed?|finish(?:ed)?|done)\b[^.?!]*\?)"
    r"(?:(?:you|they|anyone|someone|(?:the|your) team)\s+(?:\w+\s+){0,3}?)?"
    # An unlabelled number may be an amount, so it counts only right before the resolution word.
    r"(?:my\s+|the\s+)?(?:tickets?\b|case\b|#\s*\d{3}[ -]?\d{3}\b"
    r"|\d{3}[ -]?\d{3}\s+(?:(?:be|been|being)\s+)?(?:resolved|fixed|closed|sorted)\b)",
    re.IGNORECASE,
)
_QUESTION = re.compile(
    r"\?|^\s*(how|what|when|where|which|who|can|could|do|does|is|are|please)\b", re.IGNORECASE
)


def classify_with_rules(message: str) -> Classification:
    negative = bool(_NEGATIVE.search(message))
    positive = bool(_POSITIVE.search(message)) and not re.search(r"\bnot happy\b", message, re.IGNORECASE)
    sentiment = "negative" if negative else "positive" if positive else "neutral"

    if extract_ticket_numbers(message) and _STATUS_REQUEST.search(message):
        label, confidence, reason = "query", 0.8, "Mentions a ticket number and asks for an update."
    elif negative:
        label, confidence, reason = "negative_feedback", 0.6, "Contains words that signal a problem."
    elif positive and "?" not in message:
        label, confidence, reason = "positive_feedback", 0.6, "Contains words that signal thanks or praise."
    elif _QUESTION.search(message) or _STATUS_REQUEST.search(message):
        label, confidence, reason = "query", 0.6, "Phrased as a question or request."
    else:
        label, confidence, reason = "query", 0.3, "No clear signal, so the customer is asked for details."
    return Classification(label=label, sentiment=sentiment, confidence=confidence, reason=reason)
