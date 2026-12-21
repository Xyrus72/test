"""Deterministic Python date/time resolution in Asia/Dhaka.

Never raises and never returns a hard error for user mistakes: anything missing,
ambiguous, past or invalid comes back as a friendly clarification question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from .config import DEFAULT_TIMEZONE
from .nlu import fix_typos

WEEKDAY_INDEX = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
MONTH_INDEX = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MON = (
    r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_WD = r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday|tues?|wed|thu(?:rs?)?|fri)"
_NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "five": 5, "ten": 10,
    "fifteen": 15, "twenty": 20, "thirty": 30,
}

WHEN_EXAMPLES = "e.g. 'today at 5 PM', 'tomorrow at 9 AM', or 'in 30 minutes'"


@dataclass
class ParsedDateTime:
    ok: bool
    dt: datetime | None = None
    iso: str | None = None
    needs_clarification: bool = False
    error: str | None = None
    clarify_kind: str | None = None  # when | time | ampm | past | past_date


def _clarify(kind: str, message: str) -> ParsedDateTime:
    return ParsedDateTime(ok=False, needs_clarification=True, error=message, clarify_kind=kind)


def fmt_time(hour: int, minute: int) -> str:
    h12 = hour % 12 or 12
    return f"{h12}:{minute:02d} {'AM' if hour < 12 else 'PM'}"


def fmt_date_label(d: date, ref: datetime) -> str:
    if d == ref.date():
        return "today"
    if d == ref.date() + timedelta(days=1):
        return "tomorrow"
    return "on " + d.strftime("%A, %b ") + str(d.day)


def describe(dt: datetime, ref: datetime) -> str:
    return f"{fmt_date_label(dt.date(), ref)} at {fmt_time(dt.hour, dt.minute)}"


def _finalize(candidate: datetime, reference: datetime, explicit_date: bool, allow_past: bool) -> ParsedDateTime:
    if not allow_past and candidate <= reference:
        t = fmt_time(candidate.hour, candidate.minute)
        if not explicit_date:
            return _clarify(
                "past",
                f"{t} today is already in the past (it's {fmt_time(reference.hour, reference.minute)} now). "
                f"Should I set it for tomorrow at {t} instead? (yes/no)",
            )
        return _clarify(
            "past_date",
            f"{describe(candidate, reference).capitalize()} is already in the past. "
            "Please tell me a future date or time.",
        )
    return ParsedDateTime(ok=True, dt=candidate, iso=candidate.isoformat())


def resolve_datetime(
    when_text: str | None,
    now: datetime | None = None,
    timezone_name: str = DEFAULT_TIMEZONE,
    allow_past: bool = False,
) -> ParsedDateTime:
    tz = ZoneInfo(timezone_name)
    reference = now.astimezone(tz) if now is not None else datetime.now(tz)

    if not isinstance(when_text, str) or not when_text.strip():
        return _clarify("when", f"When should I remind you? ({WHEN_EXAMPLES})")

    text = fix_typos(when_text).lower()

    # 1. Full ISO datetime: 2026-12-25 16:00 / 2026-12-25T16:00:00
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})[t\s](\d{1,2}):(\d{2})", text)
    if m:
        try:
            y, mo, d, h, mi = map(int, m.groups())
            candidate = datetime(y, mo, d, h, mi, tzinfo=tz)
        except ValueError:
            return _clarify("when", f"'{m.group(0)}' is an invalid date or time. When should I remind you? ({WHEN_EXAMPLES})")
        return _finalize(candidate, reference, True, allow_past)

    # 2. Relative: in 10 minutes / after 2 hours / in half an hour
    m = re.search(
        r"\b(?:in|after)\s+(\d+|an?|one|two|three|five|ten|fifteen|twenty|thirty|half\s+an?)\s*"
        r"(minutes?|mins?|hours?|hrs?|days?|weeks?)\b",
        text,
    )
    if m:
        raw_amount, unit = m.group(1), m.group(2)
        amount = 0.5 if raw_amount.startswith("half") else float(_NUM_WORDS.get(raw_amount, raw_amount) if not raw_amount.isdigit() else int(raw_amount))
        if amount <= 0:
            return _clarify("when", f"That time needs to be in the future. When should I remind you? ({WHEN_EXAMPLES})")
        if unit.startswith("m"):
            delta = timedelta(minutes=amount)
        elif unit.startswith("h"):
            delta = timedelta(hours=amount)
        elif unit.startswith("d"):
            delta = timedelta(days=amount)
        else:
            delta = timedelta(weeks=amount)
        target = (reference + delta).replace(second=0, microsecond=0)
        return ParsedDateTime(ok=True, dt=target, iso=target.isoformat())

    # 3. Date part
    target_date: date | None = None
    time_text = text

    def _remove(match: re.Match[str]) -> None:
        nonlocal time_text
        time_text = time_text.replace(match.group(0), " ", 1)

    m_iso = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    m_dm = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}\b(?:,?\s+(\d{{4}}))?", text)
    m_md = re.search(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?", text)
    try:
        if m_iso:
            target_date = date(*map(int, m_iso.groups()))
            _remove(m_iso)
        elif m_dm or m_md:
            if m_dm:
                day, mon, year = int(m_dm.group(1)), m_dm.group(2), m_dm.group(3)
                _remove(m_dm)
            else:
                assert m_md is not None
                mon, day, year = m_md.group(1), int(m_md.group(2)), m_md.group(3)
                _remove(m_md)
            month = MONTH_INDEX[mon[:3]]
            if year:
                target_date = date(int(year), month, day)
            else:
                target_date = date(reference.year, month, day)
                if target_date < reference.date():
                    target_date = date(reference.year + 1, month, day)
    except ValueError:
        return _clarify("when", f"That date doesn't exist (invalid date). Which date did you mean? ({WHEN_EXAMPLES})")

    if target_date is None:
        if re.search(r"\bday after tomorrow\b", text):
            target_date = reference.date() + timedelta(days=2)
            time_text = re.sub(r"\bday after tomorrow\b", " ", time_text)
        elif re.search(r"\btomorrow\b", text):
            target_date = reference.date() + timedelta(days=1)
            time_text = re.sub(r"\btomorrow\b", " ", time_text)
        elif re.search(r"\b(today|tonight)\b", text):
            target_date = reference.date()
            time_text = re.sub(r"\btoday\b", " ", time_text)
        else:
            m_wd = re.search(rf"\b(next\s+|this\s+|coming\s+)?{_WD}\b", text)
            if m_wd:
                idx = WEEKDAY_INDEX[m_wd.group(2)[:3]]
                days_ahead = (idx - reference.weekday()) % 7
                if days_ahead == 0 and (m_wd.group(1) or "").strip() == "next":
                    days_ahead = 7
                target_date = reference.date() + timedelta(days=days_ahead)
                _remove(m_wd)
    explicit_date = target_date is not None

    # 4. AM/PM hints (explicit am/pm anywhere, or a part of day)
    meridiem = None
    if re.search(r"\bpm\b", text) or re.search(r"\d\s*pm\b", text):
        meridiem = "pm"
    elif re.search(r"\bam\b", text) or re.search(r"\d\s*am\b", text):
        meridiem = "am"
    elif re.search(r"\b(afternoon|evening|night|tonight)\b", text):
        meridiem = "pm"
    elif re.search(r"\bmorning\b", text):
        meridiem = "am"
    period_word = re.search(r"\b(morning|afternoon|evening|night|tonight)\b", text)
    time_text = re.sub(r"\b(?:in the\s+)?(morning|afternoon|evening|night|tonight)\b", " ", time_text)

    # 5. Time part
    hour: int | None = None
    minute = 0
    is_24h = False
    raw_time = ""

    m_ampm = re.search(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)\b", time_text)
    m_colon = re.search(r"\b(\d{1,2})[:.](\d{2})\b", time_text)
    m_at = re.search(r"\bat\s+(\d{1,2})\b", time_text)
    bare = re.sub(r"\b(?:at|on|by|around|about|the|this|in|coming|of|for|am|pm|next)\b", " ", time_text)
    bare = re.sub(r"[^\d:.\s]", " ", bare).strip()

    if m_ampm:
        h, mi, mer = int(m_ampm.group(1)), int(m_ampm.group(2) or 0), m_ampm.group(3)
        raw_time = m_ampm.group(0)
        if not (1 <= h <= 12) or not (0 <= mi <= 59):
            if 13 <= h <= 23 and 0 <= mi <= 59:
                hour, minute, is_24h = h, mi, True
            else:
                return _clarify("time", f"'{raw_time}' isn't a valid time. What time should I use? ({WHEN_EXAMPLES})")
        else:
            hour, minute, meridiem, is_24h = h, mi, mer, False
    elif m_colon:
        h, mi = int(m_colon.group(1)), int(m_colon.group(2))
        raw_time = m_colon.group(0)
        if not (0 <= h <= 23) or not (0 <= mi <= 59):
            return _clarify("time", f"'{raw_time}' isn't a valid time. What time should I use? ({WHEN_EXAMPLES})")
        hour, minute = h, mi
        is_24h = h == 0 or h >= 13 or m_colon.group(1).startswith("0")
    elif m_at or re.fullmatch(r"\d{1,2}", bare):
        h = int(m_at.group(1)) if m_at else int(bare)
        raw_time = str(h)
        if not (0 <= h <= 23):
            return _clarify("time", f"'{h}' isn't a valid hour. What time should I use? ({WHEN_EXAMPLES})")
        hour, minute = h, 0
        is_24h = h == 0 or h >= 13

    if hour is None:
        if explicit_date or period_word:
            label = fmt_date_label(target_date, reference) if target_date else ""
            if period_word:
                label = f"{label} {period_word.group(1)}".strip()
            return _clarify("time", f"What time {label} should I remind you? (e.g. '10 AM' or '4:30 PM')")
        return _clarify("when", f"I couldn't tell when you meant. When should I remind you? ({WHEN_EXAMPLES})")

    if not is_24h:
        if meridiem is None:
            label = ""
            if target_date is not None:
                label = " " + fmt_date_label(target_date, reference)
            hh = hour % 12 or 12
            return _clarify(
                "ampm",
                f"Did you mean {hh}:{minute:02d} AM or {hh}:{minute:02d} PM{label}?",
            )
        if meridiem == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12

    if target_date is None:
        target_date = reference.date()

    candidate = datetime(target_date.year, target_date.month, target_date.day, hour, minute, tzinfo=tz)
    return _finalize(candidate, reference, explicit_date, allow_past)
