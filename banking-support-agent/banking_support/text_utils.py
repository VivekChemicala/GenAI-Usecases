"""Redaction of sensitive numbers and ticket-number extraction."""

from __future__ import annotations

import re

_SENSITIVE_NUMBER = re.compile(
    r"(?<!\d)(?:"
    r"\d{9,19}"
    r"|\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{1,7}"
    r"|\d{4}[ -]\d{6}[ -]\d{5}"
    r"|\d{3}-\d{2}-\d{4}"
    r")(?!\d)"
)
_SECRET_CODE = re.compile(
    r"\b(otp|pin|cvv|passcode|password)\b(\s*(?:is|was|:|=|number|code)*\s*)(\d{3,8})(?!\d)",
    re.IGNORECASE,
)
_PASSWORD_LABEL = r"\b(password|passcode|passwd|pwd)\b"
_TEXT_PASSWORD = re.compile(
    _PASSWORD_LABEL + r"(\s*(?:(?:is|was)\b\s*[:=]?|[:=])\s*)"
    r"(?![:=]|(?:not|no|now|never|still|also|always|being|wrong|incorrect|invalid|expired|locked|blocked|"
    r"reset|rejected|declined|broken|missing|lost|forgotten|compromised|too|the|a|my)(?:[\s.,;!?]|$))"
    r"(?!\[REDACTED\])\S+"
    r"|" + _PASSWORD_LABEL + r"(\s+(?:(?:to|as|number|code)\s+)?)(?=\S*\d)(?=\S*[a-z])\S+",
    re.IGNORECASE,
)

_NUMBER = r"\d{3}[ -]?\d{3}"
_LABELLED_TICKET = re.compile(
    rf"(?:\btickets?\b\W*(?:(?:number|no|id|ref|reference|is|nos|numbers)\b\W*)*|#\s*)({_NUMBER})(?!\d)",
    re.IGNORECASE,
)
_BARE_TICKET = re.compile(
    rf"(?<![\d$£€₹.,])(?<![$£€₹]\s)(?<!rs )(?<!rs\. )(?<!usd )(?<!inr )({_NUMBER})"
    r"(?![\d%]|[.,]\d|\s*(?:dollars|rupees|usd|inr|euros|pounds)\b)",
    re.IGNORECASE,
)


def redact(text: str) -> str:
    """Mask card, account and SSN-style numbers and secret codes before they are logged or sent."""
    text = _SENSITIVE_NUMBER.sub("[REDACTED]", text)
    text = _SECRET_CODE.sub(r"\1\2[REDACTED]", text)
    return _TEXT_PASSWORD.sub(lambda m: "".join(filter(None, m.groups())) + "[REDACTED]", text)


def extract_ticket_numbers(text: str) -> list[str]:
    """Return the 6-digit ticket numbers in a message, in order and without duplicates.

    Bare numbers count only when none is labelled "ticket" or "#", or when a
    labelled one is present as part of a list ("tickets 650932 and 412076").
    Currency amounts are ignored.
    """
    labelled = _LABELLED_TICKET.findall(text)
    is_list = re.search(r"\btickets\b", text, re.IGNORECASE)
    found = _BARE_TICKET.findall(text) if not labelled or is_list else labelled
    return list(dict.fromkeys(re.sub(r"\D", "", number) for number in found))
