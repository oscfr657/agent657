"""ICS calendar reading and weekly summary tools for agent657."""

from __future__ import annotations

import datetime as dt
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import recurring_ical_events
from icalendar import Calendar
from ollama import Client, chat

from utils import DEFAULT_OLLAMA_URL, OLLAMA_MODEL, WORK_DIR

ICS_USER_AGENT = "agent657/0.1 (local AI agent; +https://github.com/oscfr657/agent657)"
REQUEST_TIMEOUT_SECONDS = 15


def _ollama_base_host(ollama_url: str) -> str | None:
    """Extracts a base host URL if a custom Ollama endpoint differs from DEFAULT_OLLAMA_URL."""
    normalized = (ollama_url or "").strip().rstrip("/")
    default_normalized = DEFAULT_OLLAMA_URL.rstrip("/")
    if not normalized or normalized == default_normalized:
        return None
    parsed = urllib.parse.urlparse(normalized)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return normalized


def _resolve_local_ics_path(source: str) -> Path:
    raw = Path(source.strip())
    if raw.is_absolute():
        resolved = raw.resolve()
    else:
        resolved = (WORK_DIR / raw).resolve()

    work_resolved = WORK_DIR.resolve()
    if resolved != work_resolved and work_resolved not in resolved.parents:
        raise ValueError(f"Path '{source}' escapes the workspace directory ({WORK_DIR}).")
    return resolved


def _load_ics_text(source: str) -> tuple[str, str]:
    cleaned = (source or "").strip()
    if not cleaned:
        raise ValueError("Please provide a local .ics file path or an http(s):// URL.")

    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme in {"http", "https"}:
        req = urllib.request.Request(
            cleaned,
            headers={
                "User-Agent": ICS_USER_AGENT,
                "Accept": "text/calendar, text/plain;q=0.9, */*;q=0.1",
            },
        )
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            raw_bytes = resp.read()
        return raw_bytes.decode("utf-8-sig", errors="replace"), cleaned

    ics_path = _resolve_local_ics_path(cleaned)
    if not ics_path.is_file():
        raise FileNotFoundError(f"ICS file not found in workspace: {ics_path}")
    return ics_path.read_text(encoding="utf-8-sig", errors="replace"), str(ics_path)


def _to_aware_datetime(value: Any, tz: ZoneInfo) -> tuple[dt.datetime, bool]:
    """Converts an iCalendar date or datetime into a timezone-aware datetime.

    Returns:
        (aware_dt, is_all_day)
    """
    if isinstance(value, dt.datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=tz), False
        return value.astimezone(tz), False
    if isinstance(value, dt.date):
        return dt.datetime(value.year, value.month, value.day, tzinfo=tz), True
    raise TypeError(f"Unsupported iCalendar date value: {value!r}")


def _extract_window_events(
    ics_text: str,
    days: int = 7,
    timezone_name: str = "Europe/Stockholm",
) -> tuple[list[dict[str, Any]], dt.datetime, dt.datetime]:
    tz = ZoneInfo(timezone_name)
    cal = Calendar.from_ical(ics_text)

    now = dt.datetime.now(tz)
    window_start = now
    window_end = now + dt.timedelta(days=max(1, int(days)))

    expanded = recurring_ical_events.of(cal).between(window_start, window_end)

    items: list[dict[str, Any]] = []
    for component in expanded:
        summary = str(component.get("SUMMARY") or "(No title)").strip()
        location = str(component.get("LOCATION") or "").strip()
        description = str(component.get("DESCRIPTION") or "").strip()
        status = str(component.get("STATUS") or "").strip()

        dtstart_prop = component.get("DTSTART")
        if dtstart_prop is None:
            continue
        start_dt, all_day = _to_aware_datetime(dtstart_prop.dt, tz)

        dtend_prop = component.get("DTEND")
        if dtend_prop is not None:
            end_dt, _ = _to_aware_datetime(dtend_prop.dt, tz)
        elif all_day:
            end_dt = start_dt + dt.timedelta(days=1)
        else:
            end_dt = start_dt

        items.append(
            {
                "summary": summary,
                "start": start_dt,
                "end": end_dt,
                "all_day": all_day,
                "location": location,
                "description": description,
                "status": status,
            }
        )

    items.sort(key=lambda item: item["start"])
    return items, window_start, window_end


def read_ics_events(
    source: str,
    days: int = 7,
    timezone: str = "Europe/Stockholm",
    max_events: int = 100,
) -> str:
    """Reads events from a .ics file or URL over the next N days.

    Args:
        source: Relative path inside WORK_DIR (e.g. 'calendar.ics') or an http(s) URL.
        days: Number of days ahead to include (default 7).
        timezone: IANA timezone name for formatting and recurrence expansion.
        max_events: Maximum number of events to include in the output.
    """
    try:
        ics_text, origin = _load_ics_text(source)
        tz = ZoneInfo(timezone)
        events, start_dt, end_dt = _extract_window_events(ics_text, days=days, timezone_name=timezone)
    except Exception as exc:
        return f"Error reading ICS source '{source}': {exc}"

    header = f"Next {max(1, int(days))} days ({tz.key}):"
    if not events:
        return f"{header}\nNo events."

    lines = [header]
    for ev in events[: max(1, int(max_events))]:
        if ev["all_day"]:
            when = f"{ev['start'].strftime('%Y-%m-%d')} (all day)"
        else:
            when = f"{ev['start'].strftime('%Y-%m-%d %H:%M')} - {ev['end'].strftime('%H:%M %Z')}"

        parts = [when, ev["summary"]]
        if ev["location"]:
            parts.append(ev["location"])
        lines.append("- " + " | ".join(parts))
    return "\n".join(lines)


def summarize_ics_next_week(
    source: str,
    days: int = 7,
    timezone: str = "Europe/Stockholm",
    model: str = OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> str:
    """Reads an .ics file or URL and produces a summary for the next week using Ollama.

    Args:
        source: Relative path inside WORK_DIR (e.g. 'calendar.ics') or an http(s) URL.
        days: Number of days ahead to summarize (default 7).
        timezone: IANA timezone name for formatting and recurrence expansion.
        model: Ollama model name (defaults to OLLAMA_MODEL from .env).
        ollama_url: Ollama endpoint URL (defaults to OLLAMA_URL from .env).
    """
    events_text = read_ics_events(source=source, days=days, timezone=timezone)
    if events_text.startswith("Error "):
        return events_text
    if "No events scheduled in this window." in events_text:
        return events_text

    messages = [
        {
            "role": "system",
            "content": (
                "You are a concise calendar assistant. Summarize the upcoming schedule using ONLY "
                "the provided calendar events. Group by day, highlight conflicts or overlaps if any, "
                "and do not invent times, locations, or attendees."
            ),
        },
        {
            "role": "user",
            "content": f"Summarize the next {days} days of events:\n\n{events_text}",
        },
    ]

    try:
        host = _ollama_base_host(ollama_url)
        client = Client(host=host) if host else None
        response = (
            client.chat(model=model, messages=messages, options={"temperature": 0.2})
            if client
            else chat(model=model, messages=messages, options={"temperature": 0.2})
        )
        summary = (response.message.content or "").strip()
        return summary or "Error: Ollama returned an empty calendar summary."
    except Exception as exc:
        return f"Error summarizing calendar with Ollama ({model}): {exc}"
