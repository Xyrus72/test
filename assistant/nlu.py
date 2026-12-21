"""Lightweight, deterministic natural-language helpers (typo fixing, time-phrase extraction,
title cleanup, question detection). Python - not the LLM - owns these decisions."""

from __future__ import annotations

import re

_TYPO_RULES: list[tuple[str, str]] = [
    (
        r"\b(?:tmorrow|tomorow|tommorow|tommorrow|tomorrw|tomorro|tommorw|tomorroww|tomarrow|"
        r"tmrw|tmrow|tmr|tmro|tmoro|2morrow|2moro|2mrw)\b",
        "tomorrow",
    ),
    (r"\b(?:tday|tdy|2day|todya|tody)\b", "today"),
    (r"\b(?:tonite|2nite|tonigh|tonigt|toninght)\b", "tonight"),
    (r"(?<![a-z])([ap])\.\s?m\.?", r"\1m"),
    (r"\b(\d{1,2})\s*o'?\s?clock\b", r"\1"),
    (r"\bnoon\b", "12 pm"),
    (r"\bmidnight\b", "12 am"),
    (r"\bmorn\b", "morning"),
    (r"\bevng\b", "evening"),
]


def fix_typos(text: str) -> str:
    """Normalize common date/time typos and shorthands without changing other text."""
    if not isinstance(text, str):
        return ""
    out = text
    for pattern, repl in _TYPO_RULES:
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


_WD = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|tues?|wed|thu(?:rs?)?|fri)"
_MON = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DAYWORD = rf"(?:day after tomorrow|tomorrow|today|tonight|(?:next|this|coming)\s+{_WD}|{_WD})"
_UNITS = r"(?:minutes?|mins?|hours?|hrs?|days?|weeks?)"

_WHEN_PATTERNS = [
    rf"\b(?:in|after)\s+(?:\d+|an?|one|two|three|five|ten|fifteen|twenty|thirty|half\s+an?)\s*{_UNITS}\b",
    r"\b\d{4}-\d{2}-\d{2}(?:[t\s]\d{1,2}:\d{2}(?::\d{2})?)?",
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}\b(?:,?\s+\d{{4}})?",
    rf"\b{_MON}\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}})?",
    rf"\b{_DAYWORD}\b(?:\s+(?:at\s+)?\d{{1,2}}\b(?![:.]\d|\s*(?:am|pm)\b|\s*{_UNITS}))?",
    rf"(?:^|(?<=\bat\s)|(?<=\bby\s))\d{{1,2}}\s+(?=(?:{_DAYWORD})\b)",
    r"\b\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm)\b",
    r"\b\d{1,2}[:.]\d{2}\b",
    r"\bat\s+\d{1,2}\b",
    r"\b(?:in the\s+)?(?:morning|afternoon|evening|night)\b",
    r"\bpm\b",
]


def _when_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for pattern in _WHEN_PATTERNS:
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            if m.end() > m.start():
                spans.append((m.start(), m.end()))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def extract_when_phrase(text: str) -> str:
    """Return only the date/time words from a sentence, e.g.
    'i have meeting at tmorrow 10' -> 'tomorrow 10'."""
    fixed = fix_typos(text)
    parts = [fixed[s:e].strip() for s, e in _when_spans(fixed)]
    return re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip()


def strip_when(text: str) -> str:
    fixed = fix_typos(text)
    out, last = [], 0
    for s, e in _when_spans(fixed):
        out.append(fixed[last:s])
        last = e
    out.append(fixed[last:])
    return re.sub(r"\s+", " ", " ".join(out)).strip()


_LEADING = re.compile(
    r"^\s*(?:(?:please|hey|ok|okay|so|also|and)\s*,?\s+|(?:can|could|would|will)\s+you\s+)*"
    r"(?:remind\s+me(?:\s+(?:to|about|of|that))?"
    r"|set\s+(?:up\s+)?(?:a\s+|an\s+|my\s+)?(?:reminder|alarm|alert)(?:\s+(?:for|to|about|that|of))?"
    r"|(?:add|create|make)\s+(?:a\s+|an\s+)?(?:reminder|alarm)(?:\s+(?:for|to|about|of))?"
    r"|don'?t\s+let\s+me\s+forget(?:\s+(?:to|about))?"
    r"|i\s+(?:have|got|need\s+to|have\s+to|must|should|gotta|will|am\s+having)"
    r"|i'?ve\s+got|there(?:'s|\s+is)|reminder(?:\s+(?:for|to|about))?)\s*",
    flags=re.IGNORECASE,
)


def clean_reminder_title(text: str) -> str:
    """Strip time phrases and trigger words, leaving just what to remind about."""
    if not isinstance(text, str):
        return ""
    t = strip_when(text)
    t = re.split(r"\s+(?:and|then|also)\s+(?:please\s+)?(?:list|show|tell|what)\b", t, maxsplit=1, flags=re.IGNORECASE)[0]
    for _ in range(3):
        t = _LEADING.sub("", t)
    t = re.sub(r"^(?:a|an|the|my)\s+", "", t, flags=re.IGNORECASE)
    for _ in range(3):
        t = re.sub(r"[\s,.;:!?-]*\b(?:at|on|by|for|in|around|about|this|next|coming|from|of)\s*$", "", t, flags=re.IGNORECASE)
    return t.strip(" ,.;:!?-\"'")


_QUESTION_START = re.compile(
    r"^(?:do|does|did|what|when|which|where|who|is|are|am\s+i|have\s+i|has|how|any|will\s+i|should\s+i)\b",
    re.IGNORECASE,
)
_ACTION_WORDS = re.compile(r"\b(?:remind\s+me|add|set|create|save|schedule|put)\b", re.IGNORECASE)


def is_question(text: str) -> bool:
    """True when the user is asking about something rather than requesting a change."""
    t = (text or "").strip()
    if not t or _ACTION_WORDS.search(t):
        return False
    return t.endswith("?") or bool(_QUESTION_START.match(t))
