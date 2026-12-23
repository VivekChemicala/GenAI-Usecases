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
    _PASSWORD_LABEL + r"(\s*(?:(?:is|was)\b\s*)?[:=]\s*)"
    r"(?!(?:(?:is|was|still)\s+)?(?:not|never|no longer|(?:is|does|did|wo)n['’]?t)\s+"
    r"(?:work(?:s|ed|ing)?|accepted|recogni[sz]ed|valid)\b)(?!\[REDACTED\])\S+"
    r"|" + _PASSWORD_LABEL + r"(\s*(?:is|was)\b\s*)"
    # Words that describe a password problem are kept, because the classifier needs them.
    r"(?![:=]|(?:[a-z]+(?:ing|ed|ly)|not|no|now|never|still|also|always|wrong|incorrect|invalid|reset|broken|"
    r"lost|forgotten|useless|unusable|bad|old|weak|gone|stuck|too|the|a|my)(?:[\s.,;!?]|$))"
    r"(?!\[REDACTED\])\S+"
    r"|" + _PASSWORD_LABEL + r"(\s+(?:(?:to|as|number|code)\s+)?)(?=\S*\d)(?=\S*[a-z])\S+",
    re.IGNORECASE,
)

_NUMBER = r"\d{3}[ -]?\d{3}"
_NOT_AMOUNT = r"(?!\d|\s*(?:dollars|rupees|usd|inr|euros|pounds)\b)"
_LABEL_WORDS = r"\W*(?:(?:number|no|id|ref|reference|is|are|nos|numbers)\b\W*)*"
_LABELLED_TICKET = re.compile(rf"(?:\bticket\b{_LABEL_WORDS}|#\s*)({_NUMBER})(?!\d)", re.IGNORECASE)
_LIST_JOINER = r"(?:[\s,;&/+#]|\b(?:and|or|plus|also|then|as well as|ticket|number)\b)+"
_TICKET_LIST = re.compile(
    rf"\btickets\b{_LABEL_WORDS}({_NUMBER}(?!\d)(?:{_LIST_JOINER}{_NUMBER}{_NOT_AMOUNT})*)",
    re.IGNORECASE,
)
_BARE_TICKET = re.compile(
    rf"(?<![\d$£€₹.])(?:(?<=\d{{6}},)|(?<!,))(?<![$£€₹]\s)(?<!rs )(?<!rs\. )(?<!usd )(?<!inr )({_NUMBER})"
    rf"(?!%|\.\d|,(?!\d{{6}}(?!\d))\d){_NOT_AMOUNT}",
    re.IGNORECASE,
)


def redact(text: str) -> str:
    """Mask card, account and SSN-style numbers and secret codes before they are logged or sent."""
    text = _SENSITIVE_NUMBER.sub("[REDACTED]", text)
    text = _SECRET_CODE.sub(r"\1\2[REDACTED]", text)
    return _TEXT_PASSWORD.sub(lambda m: "".join(filter(None, m.groups())) + "[REDACTED]", text)


def extract_ticket_numbers(text: str) -> list[str]:
    """Return the 6-digit ticket numbers in a message, in order and without duplicates.

    A number counts when it is labelled "ticket" or "#", or is in a list that follows "tickets".
    Bare numbers count only when no number is labelled. Currency amounts are ignored.
    """
    labelled = [(m.start(1), m[1]) for m in _LABELLED_TICKET.finditer(text)]
    for match in _TICKET_LIST.finditer(text):
        labelled += [(match.start(1) + m.start(), m[0]) for m in re.finditer(_NUMBER, match[1])]
    found = [number for _, number in sorted(labelled)] or _BARE_TICKET.findall(text)
    return list(dict.fromkeys(re.sub(r"\D", "", number) for number in found))
