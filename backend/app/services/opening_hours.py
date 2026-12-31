"""Lightweight deterministic parser for common OpenStreetMap opening_hours strings."""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

DAY_MAP: Dict[str, int] = {
    "mo": 0,
    "tu": 1,
    "we": 2,
    "th": 3,
    "fr": 4,
    "sa": 5,
    "su": 6,
}

MONTH_MAP: Dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

TIME_RANGE_RE = re.compile(
    r"^(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})(\+)?$"
)
DAY_TOKEN_RE = re.compile(
    r"^(mo|tu|we|th|fr|sa|su)(?:-(mo|tu|we|th|fr|sa|su))?$", re.IGNORECASE
)
MONTH_PREFIX_RE = re.compile(
    r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"(?:\s+\d{1,2})?"
    r"(?:\s*-\s*(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)(?:\s+\d{1,2})?)?"
    r"(?:\s+|$)",
    re.IGNORECASE,
)
# Specific date holiday clause like "May 01 off", "Jan 01, Dec 25 off"
DATE_SPECIFIC_RE = re.compile(
    r"^(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+\d{1,2}",
    re.IGNORECASE,
)


def _expand_day_range(start_day: int, end_day: int) -> List[int]:
    if start_day <= end_day:
        return list(range(start_day, end_day + 1))
    # Wrap-around range like Sa-Th -> [5, 6, 0, 1, 2, 3]
    return list(range(start_day, 7)) + list(range(0, end_day + 1))


def _month_in_range(month: int, start_m: int, end_m: int) -> bool:
    if start_m <= end_m:
        return start_m <= month <= end_m
    return month >= start_m or month <= end_m


def _parse_time_ranges(spec: str) -> Optional[List[Tuple[int, int]]]:
    intervals: List[Tuple[int, int]] = []
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        return None

    for part in parts:
        m = TIME_RANGE_RE.match(part)
        if not m:
            return None
        sh, sm, eh, em = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        if not (0 <= sh <= 24 and 0 <= sm < 60 and 0 <= eh <= 24 and 0 <= em < 60):
            return None
        start_min = sh * 60 + sm
        end_min = eh * 60 + em
        if end_min <= start_min:
            # Handle late-night closing after midnight (e.g., 09:00-00:45 or 18:00-02:00)
            end_min += 24 * 60
        intervals.append((start_min, end_min))
    return intervals


def _parse_day_selector(selector: str) -> Optional[List[int]]:
    days: List[int] = []
    tokens = [t.strip() for t in selector.split(",") if t.strip()]
    if not tokens:
        return None

    saw_valid = False
    for token in tokens:
        low = token.lower()
        # Ignore public holiday tokens inside a combined selector like "Mo-Su,PH"
        if low in {"ph", "sh"}:
            continue
        m = DAY_TOKEN_RE.match(low)
        if not m:
            return None
        saw_valid = True
        d1 = DAY_MAP[m.group(1).lower()]
        if m.group(2):
            d2 = DAY_MAP[m.group(2).lower()]
            for d in _expand_day_range(d1, d2):
                if d not in days:
                    days.append(d)
        else:
            if d1 not in days:
                days.append(d1)
    return days if saw_valid else None


def parse_opening_hours(
    raw: Optional[str],
    target_date: Optional[date] = None,
) -> Tuple[Optional[Dict[int, List[Tuple[int, int]]]], str]:
    """
    Parses common OSM opening_hours strings into a weekday -> [(start_min, end_min)] map.
    Returns (schedule_by_weekday, confidence) where confidence is 'high', 'medium', or 'unknown'.
    Never raises on exotic strings.
    """
    if not raw or not isinstance(raw, str):
        return None, "unknown"

    cleaned = raw.strip()
    if not cleaned:
        return None, "unknown"

    if cleaned.lower() == "24/7":
        return {d: [(0, 24 * 60)] for d in range(7)}, "high"

    # Reject obvious non-standard / conditional / sunrise-sunset expressions safely
    lowered_full = cleaned.lower()
    if any(
        tok in lowered_full
        for tok in ("sunrise", "sunset", "dawn", "dusk", "appointment", "varies", "unknown")
    ):
        return None, "unknown"

    schedule: Dict[int, List[Tuple[int, int]]] = {}
    parsed_any = False
    had_partial_skip = False

    clauses = [c.strip() for c in cleaned.split(";") if c.strip()]
    for clause in clauses:
        # Remove inline quoted comments like '"last entry 16:30"'
        clause_no_comment = re.sub(r'"[^"]*"', "", clause).strip()
        if not clause_no_comment:
            continue

        low_clause = clause_no_comment.lower()

        # Skip pure public holiday / specific date holiday exceptions (e.g., "PH off", "Dec 25 off")
        if low_clause.startswith(("ph ", "ph,", "sh ")):
            continue
        if DATE_SPECIFIC_RE.match(clause_no_comment):
            continue

        # Handle optional month-range prefix like "Mar-Oct Tu-Su 10:00-18:00"
        m_month = MONTH_PREFIX_RE.match(clause_no_comment)
        if m_month:
            m1 = MONTH_MAP[m_month.group(1).lower()]
            m2 = MONTH_MAP[m_month.group(2).lower()] if m_month.group(2) else m1
            remainder = clause_no_comment[m_month.end() :].strip()
            if not remainder:
                continue
            if target_date is not None:
                if not _month_in_range(target_date.month, m1, m2):
                    continue
                clause_no_comment = remainder
            else:
                # Without a target_date we cannot know which seasonal rule applies;
                # skip month-scoped rule and mark medium/unknown confidence.
                had_partial_skip = True
                continue

        # Check for bare time ranges (no weekday prefix -> applies to all days 0..6)
        bare_times = _parse_time_ranges(clause_no_comment)
        if bare_times is not None:
            for d in range(7):
                schedule[d] = list(bare_times)
            parsed_any = True
            continue

        # Split into weekday selector and time/status spec
        # Find first whitespace separating selector from times/status
        parts = clause_no_comment.split(None, 1)
        if len(parts) != 2:
            had_partial_skip = True
            continue

        selector_raw, spec_raw = parts[0].strip(), parts[1].strip()
        days = _parse_day_selector(selector_raw)
        if not days:
            had_partial_skip = True
            continue

        spec_low = spec_raw.lower()
        if spec_low in {"off", "closed"}:
            for d in days:
                schedule[d] = []
            parsed_any = True
            continue
        if spec_low in {"open", "24/7"}:
            for d in days:
                schedule[d] = [(0, 24 * 60)]
            parsed_any = True
            continue

        intervals = _parse_time_ranges(spec_raw)
        if intervals is None:
            had_partial_skip = True
            continue

        for d in days:
            schedule[d] = list(intervals)
        parsed_any = True

    if not parsed_any:
        return None, "unknown"

    confidence = "medium" if had_partial_skip else "high"
    return schedule, confidence


def _extract_opening_hours_raw(poi: Any) -> Optional[str]:
    if poi is None:
        return None
    if isinstance(poi, str):
        return poi
    if isinstance(poi, dict):
        return poi.get("opening_hours_raw") or (poi.get("raw_tags") or {}).get("opening_hours")
    raw = getattr(poi, "opening_hours_raw", None)
    if raw:
        return raw
    raw_tags = getattr(poi, "raw_tags", None)
    if isinstance(raw_tags, dict):
        return raw_tags.get("opening_hours")
    return None


def is_poi_open_on(
    poi: Any,
    weekday_int: int,
    start_min: int,
    end_min: int,
    *,
    target_date: Optional[date] = None,
) -> Tuple[bool, str]:
    """
    Checks whether `poi` is open on `weekday_int` (0=Mon .. 6=Sun) during [start_min, end_min].
    Returns (is_open, confidence). Falls back gracefully to (True, 'unknown') on missing/exotic rules.
    """
    if not (0 <= weekday_int <= 6):
        return True, "unknown"

    raw = _extract_opening_hours_raw(poi)
    schedule, confidence = parse_opening_hours(raw, target_date=target_date)
    if schedule is None or confidence == "unknown":
        return True, "unknown"

    # If the parsed schedule explicitly mentions this weekday (even as [] for off), check it.
    # If the schedule omitted this weekday (e.g. "Mo-Fr 09:00-18:00" checked on Saturday):
    # standard OSM semantics mean omitted days are closed when high-confidence schedule exists.
    intervals = schedule.get(weekday_int, [])
    if not intervals:
        return False, confidence

    eff_end = max(end_min, start_min + 1)
    for open_start, open_end in intervals:
        if open_start <= start_min and eff_end <= open_end:
            return True, confidence

    return False, confidence
