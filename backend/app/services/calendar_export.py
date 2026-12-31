"""RFC 5545 iCalendar (.ics) exporter for Dayfold trips."""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from typing import List
from zoneinfo import ZoneInfo

from app.models.spatial import Destination
from app.models.trip import Trip


def _ics_escape(value: str) -> str:
    """Escapes special characters per RFC 5545 section 3.3.11."""
    return (
        (value or "")
        .replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
    )


def _fold_ics_line(line: str) -> str:
    """Folds a content line to <= 75 UTF-8 octets per RFC 5545 section 3.1."""
    encoded = line.encode("utf-8")
    if len(encoded) <= 75:
        return line

    chunks: List[str] = []
    current = ""
    limit = 75
    for ch in line:
        cand = current + ch
        if len(cand.encode("utf-8")) > limit:
            chunks.append(current)
            current = " " + ch
            limit = 75
        else:
            current = cand
    if current:
        chunks.append(current)
    return "\r\n".join(chunks)


def _to_utc_stamp(dt_local: datetime, tz_name: str) -> str:
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = timezone.utc
    aware = dt_local.replace(tzinfo=tz)
    as_utc = aware.astimezone(timezone.utc)
    return as_utc.strftime("%Y%m%dT%H%M%SZ")


def build_trip_ics(trip: Trip, destination: Destination) -> str:
    """Builds a standards-compliant RFC 5545 .ics calendar payload for all planned stops."""
    tz_name = destination.timezone or "UTC"
    dtstamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    lines: List[str] = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Dayfold//Deterministic Travel Planner//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        f"X-WR-CALNAME:{_ics_escape(trip.title)}",
        f"X-WR-TIMEZONE:{_ics_escape(tz_name)}",
    ]

    sorted_days = sorted(trip.days or [], key=lambda d: d.day_index)
    for day in sorted_days:
        sorted_items = sorted(day.items or [], key=lambda it: it.position)
        for item in sorted_items:
            if item.status != "planned":
                continue

            start_t = item.start_time_local or time(9, 30)
            end_t = item.end_time_local
            start_dt = datetime.combine(day.trip_date, start_t)
            if end_t is not None and end_t > start_t:
                end_dt = datetime.combine(day.trip_date, end_t)
            else:
                end_dt = start_dt + timedelta(minutes=60)

            dtstart_utc = _to_utc_stamp(start_dt, tz_name)
            dtend_utc = _to_utc_stamp(end_dt, tz_name)

            maps_url = (
                f"https://www.google.com/maps/search/?api=1&query="
                f"{item.lat_snapshot:.6f},{item.lon_snapshot:.6f}"
            )
            desc_parts = [
                f"Day {day.day_index + 1} ({day.area_label or destination.name})",
                f"Category: {item.category_snapshot} ({item.indoor_outdoor_snap})",
                f"Google Maps: {maps_url}",
            ]
            if item.user_note:
                desc_parts.append(f"Note: {item.user_note}")
            description = "\n".join(desc_parts)
            location = f"{item.poi_name_snapshot}, {destination.name}"

            lines.extend(
                [
                    "BEGIN:VEVENT",
                    f"UID:{item.id}@dayfold.app",
                    f"DTSTAMP:{dtstamp}",
                    f"DTSTART:{dtstart_utc}",
                    f"DTEND:{dtend_utc}",
                    f"SUMMARY:{_ics_escape(item.poi_name_snapshot)}",
                    f"LOCATION:{_ics_escape(location)}",
                    f"DESCRIPTION:{_ics_escape(description)}",
                    f"GEO:{item.lat_snapshot:.6f};{item.lon_snapshot:.6f}",
                    "END:VEVENT",
                ]
            )

    lines.append("END:VCALENDAR")
    folded = [_fold_ics_line(line) for line in lines]
    return "\r\n".join(folded) + "\r\n"
