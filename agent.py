"""Thin Strands + Ollama agent layer for golf-weather-assistant.

Exposes two read-only tools:
- `get_golf_weather(course, date, holes=18, finish_by=None)` for a single course.
- `compare_golf_weather(courses, date, holes=18, finish_by=None)` for comparing up to three unique courses on one date.

It resolves courses via `courses.json`, fetches hourly data through `weather.py`,
and ranks playable windows using pure-Python `ranking.py`.
"""

from __future__ import annotations

import argparse
from contextvars import ContextVar
from datetime import date as dt_date, datetime, timedelta
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Callable, Sequence
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from ranking import (
    DEFAULT_ROUND_PREFERENCES,
    compare_course_rounds,
    evaluate_round_window,
    merge_round_preferences,
    rank_rounds,
)
from weather import WeatherError, fetch_forecast, load_courses, resolve_course, validate_booking_url

try:
    from strands import Agent, tool
    from strands.models.ollama import OllamaModel
except ImportError:  # pragma: no cover - allows importing/testing tool without Strands installed
    Agent = None  # type: ignore[assignment]
    OllamaModel = None  # type: ignore[assignment]

    def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
        return fn


DEFAULT_COURSES_PATH = Path(__file__).resolve().parent / "courses.json"
DEFAULT_FAVORITES_PATH = Path(__file__).resolve().parent / "favorites.json"
DEFAULT_SAVED_ROUND_PATH = Path(__file__).resolve().parent / "saved_round.json"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:4b"
LOCAL_OLLAMA_HOSTS = {"localhost", "127.0.0.1", "::1"}
LOCAL_TZ = ZoneInfo("America/Los_Angeles")
_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}
HOLE_DURATIONS: dict[int, int] = {9: 2, 18: 4}
MAX_COMPARISON_COURSES = 3
SYSTEM_PROMPT = (
    "You are a concise golf weather assistant. "
    "For one course, call get_golf_weather(course, date, holes=18, finish_by=None) with the course name/alias "
    "and the date phrase unchanged (YYYY-MM-DD, 'today', 'tomorrow', or 'this Saturday'). "
    "For comparing multiple courses on the same date, make one call to "
    "compare_golf_weather(courses, date, holes=18, finish_by=None) passing the date phrase unchanged; "
    "do not call get_golf_weather repeatedly to compare courses. "
    "When the user explicitly asks to compare their favorite courses (e.g. 'my favorites' or 'my favorite courses'), "
    "make one call to compare_golf_weather(courses=['favorites'], date, holes=18, finish_by=None) passing the date phrase, "
    "holes, and finish_by unchanged; do not guess or invent course names. "
    "Pass optional holes (9 for an estimated 2-hour round, 18 for an estimated 4-hour round; default 18) "
    "and finish_by (e.g. '4 p.m.', '4:30 PM', or '16:00') when the user specifies hole count or a finish-by time. "
    "If a tool returns an error asking for an explicit date, a narrower course list (at most 3), "
    "a valid hole count (9 or 18), or a clear finish-by time, relay that request clearly. "
    "Never invent weather values, dates, or aliases, and never imply a tee time is available to book. "
    "Follow the Python ordering verbatim, limit any recommendation to the courses successfully checked, "
    "and for favorites comparisons name every course checked. "
    "Report the selected hole count, tee-off time, estimated finish time (described as estimated), "
    "key weather reasons, and the finish-by cutoff when supplied. "
    "Use exact forecast values or an accurate range; do not turn forecast values into greater-than claims. "
    "Keep schedule conflicts, unresolved courses, forecast failures, and insufficient data separate "
    "rather than ranking them as bad weather. "
    "If status is 'schedule_conflict', state clearly that no tee-off window fits the requested estimated duration and cutoff. "
    "If status is 'fallback', state explicitly that no window of the requested estimated duration qualified, "
    "call the windows unqualified fallbacks (never 'Best window'), "
    "use unambiguous local times (e.g. '10:00 a.m.–noon', '11:00 a.m.–1:00 p.m.'), "
    "if fallback times match across courses state the shared time once while preserving course-specific weather values, "
    "and when finish_by was supplied state once that the unqualified fallback windows fit the cutoff "
    "(<cutoff>) but miss your weather preferences. "
    "If status is 'tie', report the tied courses explicitly instead of picking one."
)
_DEBUG = False
_LAST_FAVORITES_RESULT: dict[str, Any] | None = None
_LAST_TOOL_RESULT: dict[str, Any] | None = None
_CAPTURE_CTX: ContextVar[dict[str, Any] | None] = ContextVar("_CAPTURE_CTX", default=None)


def _record_tool_result(result: dict[str, Any], *, is_favorites: bool = False) -> None:
    """Record tool output in the active request capture dict, or module globals for CLI compatibility."""
    capture = _CAPTURE_CTX.get()
    if capture is not None:
        if is_favorites:
            capture["last_favorites_result"] = result
        else:
            capture["last_tool_result"] = result
        return
    global _LAST_FAVORITES_RESULT, _LAST_TOOL_RESULT
    if is_favorites:
        _LAST_FAVORITES_RESULT = result
    else:
        _LAST_TOOL_RESULT = result


def _build_system_prompt(now: datetime | None = None) -> str:
    """Build system prompt with today's America/Los_Angeles date and 7-day calendar."""
    local_now = now.astimezone(LOCAL_TZ) if now is not None else datetime.now(LOCAL_TZ)
    days = ", ".join(
        f"{(local_now + timedelta(days=i)).strftime('%A')}={(local_now + timedelta(days=i)).strftime('%Y-%m-%d')}"
        for i in range(7)
    )
    return (
        f"{SYSTEM_PROMPT} "
        f"Today is {local_now.strftime('%A, %Y-%m-%d')} (America/Los_Angeles). "
        f"Next 7 days: {days}."
    )


def resolve_target_date(date_str: str, now: datetime | None = None) -> str:
    """Resolve an ISO date or unambiguous relative phrase in America/Los_Angeles.

    Supported: YYYY-MM-DD, 'today', 'tomorrow', '<weekday>', 'this <weekday>'.
    Ambiguous or unsupported phrases (including 'next <weekday>') raise ValueError.
    """
    cleaned = re.sub(r"\s+", " ", date_str.strip()).rstrip(".?!")
    if not cleaned:
        raise ValueError("Please provide an explicit date in YYYY-MM-DD format.")

    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", cleaned):
        try:
            dt_date.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError(
                f"Invalid date {date_str!r}; please provide an explicit date in YYYY-MM-DD format."
            ) from exc
        return cleaned

    local_today = (now.astimezone(LOCAL_TZ) if now is not None else datetime.now(LOCAL_TZ)).date()
    lowered = cleaned.lower()

    if lowered == "today":
        return local_today.isoformat()
    if lowered == "tomorrow":
        return (local_today + timedelta(days=1)).isoformat()

    weekday_match = re.fullmatch(
        r"(?:this )?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)",
        lowered,
    )
    if weekday_match:
        target_weekday = _WEEKDAYS[weekday_match.group(1)]
        days_ahead = (target_weekday - local_today.weekday()) % 7
        return (local_today + timedelta(days=days_ahead)).isoformat()

    raise ValueError(
        f"Unsupported or ambiguous date {date_str!r}; please provide an explicit date in YYYY-MM-DD format."
    )


def parse_finish_by(finish_by: str) -> tuple[int, str]:
    """Parse a same-day San Diego local finish-by time into (minutes_since_midnight, 'HH:MM').

    Accepts clear 12-hour forms with AM/PM (e.g. '4 p.m.', '4:30 PM', '9am')
    and 24-hour HH:MM forms (e.g. '16:00', '15:59'). Rejects ambiguous or
    unsupported values such as 'by 4', '4', '16', or 'before dark'.
    """
    if isinstance(finish_by, bool) or not isinstance(finish_by, str):
        raise ValueError(
            "Please provide a clear same-day finish-by time such as '4 p.m.', '4:30 PM', or '16:00'."
        )
    cleaned = re.sub(r"\s+", " ", finish_by.strip().lower()).rstrip(".?!")
    if not cleaned:
        raise ValueError(
            "finish_by cannot be empty; please provide a clear time such as '4 p.m.', '4:30 PM', or '16:00'."
        )

    cleaned = cleaned.replace("p.m.", "pm").replace("a.m.", "am")
    cleaned = cleaned.replace("p.m", "pm").replace("a.m", "am")

    match_12 = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)", cleaned)
    if match_12:
        hour = int(match_12.group(1))
        minute = int(match_12.group(2)) if match_12.group(2) is not None else 0
        meridiem = match_12.group(3)
        if not 1 <= hour <= 12 or not 0 <= minute <= 59:
            raise ValueError(
                f"Invalid finish_by time {finish_by!r}; please use a clear time such as '4 p.m.', '4:30 PM', or '16:00'."
            )
        hour_24 = (0 if hour == 12 else hour) if meridiem == "am" else (12 if hour == 12 else hour + 12)
        return hour_24 * 60 + minute, f"{hour_24:02d}:{minute:02d}"

    match_24 = re.fullmatch(r"(\d{1,2}):(\d{2})", cleaned)
    if match_24:
        hour = int(match_24.group(1))
        minute = int(match_24.group(2))
        if (0 <= hour <= 23 and 0 <= minute <= 59) or (hour == 24 and minute == 0):
            return hour * 60 + minute, f"{hour:02d}:{minute:02d}"

    raise ValueError(
        f"Ambiguous or unsupported finish_by time {finish_by!r}; "
        "please clarify with a clear local time such as '4 p.m.', '4:30 PM', or '16:00'."
    )


def _build_round_prefs(
    holes: int = 18,
    finish_by: str | None = None,
) -> tuple[dict[str, Any], str | None, str | None]:
    """Validate holes and finish_by, returning (prefs, finish_by_label, schedule_conflict_reason)."""
    if isinstance(holes, bool) or not isinstance(holes, int) or holes not in HOLE_DURATIONS:
        raise ValueError(f"holes must be 9 or 18, got {holes!r}.")
    duration_hours = HOLE_DURATIONS[holes]
    prefs: dict[str, Any] = {"round_hours": duration_hours}
    start_hour = int(DEFAULT_ROUND_PREFERENCES["start_hour"])
    cutoff_minutes = int(DEFAULT_ROUND_PREFERENCES["end_hour"]) * 60
    finish_by_label: str | None = None

    if finish_by is not None:
        cutoff_minutes, finish_by_label = parse_finish_by(finish_by)
        prefs["finish_by_minutes"] = cutoff_minutes

    schedule_conflict_reason: str | None = None
    if cutoff_minutes < (start_hour + duration_hours) * 60:
        cutoff_str = finish_by_label or f"{cutoff_minutes // 60:02d}:{cutoff_minutes % 60:02d}"
        schedule_conflict_reason = (
            f"Schedule conflict: no hourly tee-off window starting at or after {start_hour:02d}:00 "
            f"fits a {holes}-hole round (estimated {duration_hours} hours) finishing by {cutoff_str}."
        )
    return prefs, finish_by_label, schedule_conflict_reason


def run_single_course_forecast(
    course: str,
    date: str,
    holes: int = 18,
    finish_by: str | None = None,
    *,
    catalog: list[dict[str, Any]] | None = None,
    fetch_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run a single-course forecast request without mutating module globals.

    Returns (result_dict, should_record_last_result).
    """
    if "://" in course:
        return {"error": "Pass a course name or alias, not a URL."}, False

    try:
        round_prefs, finish_by_label, schedule_conflict_reason = _build_round_prefs(
            holes=holes,
            finish_by=finish_by,
        )
        target_date = resolve_target_date(date)
        courses = catalog if catalog is not None else load_courses(DEFAULT_COURSES_PATH)
        resolved = resolve_course(course, courses)
    except (KeyError, ValueError) as exc:
        return {"error": str(exc)}, False

    duration_hours = int(round_prefs["round_hours"])
    if schedule_conflict_reason is not None:
        return {
            "course": resolved["name"],
            "course_id": resolved["id"],
            "location": resolved.get("location", ""),
            "date": target_date,
            "holes": holes,
            "estimated_duration_hours": duration_hours,
            "finish_by": finish_by_label,
            "status": "schedule_conflict",
            "windows": [],
            "fallback": {
                "label": "schedule_conflict",
                "window": None,
                "explanation": schedule_conflict_reason,
            },
        }, True

    active_fetch = fetch_fn if fetch_fn is not None else fetch_forecast
    try:
        hourly = active_fetch(resolved, start_date=target_date, end_date=target_date)
    except WeatherError as exc:
        return {"error": str(exc)}, False

    day_hours = [hour for hour in hourly if hour["time"].startswith(target_date)]
    if not day_hours:
        return {
            "course": resolved["name"],
            "course_id": resolved["id"],
            "date": target_date,
            "holes": holes,
            "estimated_duration_hours": duration_hours,
            "finish_by": finish_by_label,
            "windows": [],
            "error": f"No forecast hours available for {target_date}.",
        }, True

    ranked = rank_rounds(day_hours, preferences=round_prefs)
    return {
        "course": resolved["name"],
        "course_id": resolved["id"],
        "location": resolved.get("location", ""),
        "date": target_date,
        "holes": holes,
        "estimated_duration_hours": duration_hours,
        "finish_by": finish_by_label,
        "status": ranked["status"],
        "windows": ranked["windows"][:5],
        "fallback": ranked["fallback"],
    }, True


@tool
def get_golf_weather(
    course: str,
    date: str,
    holes: int = 18,
    finish_by: str | None = None,
) -> dict[str, Any]:
    """Get ranked tee-time windows and reasons for a golf course on a given date.

    Args:
        course: Course name, ID, or alias from courses.json (not a URL).
        date: Target date as YYYY-MM-DD, 'today', 'tomorrow', or 'this <weekday>' (America/Los_Angeles).
        holes: Number of holes to plan for: 9 (estimated 2 hours) or 18 (estimated 4 hours; default: 18).
        finish_by: Optional same-day San Diego local finish-by time (e.g. '4 p.m.', '4:30 PM', or '16:00').
    """
    result, should_record = run_single_course_forecast(
        course=course,
        date=date,
        holes=holes,
        finish_by=finish_by,
    )
    if should_record:
        _record_tool_result(result, is_favorites=False)
    if should_record and "error" not in result and _DEBUG:
        print(
            f"[DEBUG tool input] course={course!r} date={date!r} "
            f"holes={holes!r} finish_by={finish_by!r}",
            file=sys.stderr,
        )
        print(f"[DEBUG tool output] {result}", file=sys.stderr)
    return result


def _is_favorites_token(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() == "favorites"


def _validate_favorite_ids(
    data: Any,
    catalog: list[dict[str, Any]],
    *,
    source: str,
) -> list[dict[str, Any]]:
    """Validate 1-3 distinct canonical course IDs and return matching catalog records."""
    format_hint = (
        f"Provide a JSON list of 1 to {MAX_COMPARISON_COURSES} distinct "
        "canonical course IDs from courses.json (for example: [\"<course-id-1>\", \"<course-id-2>\"])."
    )
    if not isinstance(data, list) or not data:
        raise ValueError(f"{source} must be a non-empty JSON list. {format_hint}")

    if len(data) > MAX_COMPARISON_COURSES:
        raise ValueError(
            f"{source} has {len(data)} entries; at most {MAX_COMPARISON_COURSES} "
            "distinct canonical course IDs are allowed. Remove extra entries instead of truncating."
        )

    catalog_by_id = {course["id"]: course for course in catalog if isinstance(course.get("id"), str)}
    resolved: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(data):
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(
                f"Invalid entry at index {idx} in {source}: expected a non-empty canonical course ID string."
            )
        if entry != entry.strip() or entry not in catalog_by_id:
            raise ValueError(
                f"Unknown course ID {entry!r} in {source}. "
                "Use exact canonical 'id' values from courses.json (not display names or aliases)."
            )
        if entry in seen_ids:
            raise ValueError(
                f"Duplicate course ID {entry!r} in {source}. Favorites must contain distinct course IDs."
            )
        seen_ids.add(entry)
        resolved.append(catalog_by_id[entry])
    return resolved


def load_favorites(path: Path, catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Load and strictly validate 1-3 distinct canonical course IDs from favorites.json."""
    format_hint = (
        f"Create {path} containing a JSON list of 1 to {MAX_COMPARISON_COURSES} distinct "
        "canonical course IDs from courses.json (for example: [\"<course-id-1>\", \"<course-id-2>\"])."
    )
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ValueError(f"Favorites file not found at {path}. {format_hint}") from exc
    except OSError as exc:
        raise ValueError(f"Could not read favorites file at {path}: {exc}. {format_hint}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in favorites file {path}: {exc.msg}. {format_hint}") from exc

    return _validate_favorite_ids(data, catalog, source=f"Favorites file {path}")


def save_favorites(
    course_ids: list[str],
    path: Path,
    catalog: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate and atomically save 1-3 distinct canonical course IDs to favorites.json."""
    resolved = _validate_favorite_ids(course_ids, catalog, source="Favorites list")
    canonical_ids = [course["id"] for course in resolved]
    try:
        _atomic_write_json(path, canonical_ids)
    except OSError as exc:
        raise OSError(f"Could not write favorites file at {path}: {exc}") from exc
    return resolved


def _format_number(value: float, decimals: int = 1) -> str:
    formatted = f"{value:.{decimals}f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return formatted


def _format_clock_parts(hour: int, minute: int) -> tuple[str, str]:
    if minute == 0 and hour == 12:
        return "noon", ""
    if minute == 0 and hour == 0:
        return "midnight", ""
    meridiem = "a.m." if hour < 12 else "p.m."
    hour_12 = 12 if hour % 12 == 0 else hour % 12
    return f"{hour_12}:{minute:02d}", meridiem


def _format_clock_time(iso_str: str) -> str:
    dt = datetime.fromisoformat(iso_str)
    hm, meridiem = _format_clock_parts(dt.hour, dt.minute)
    return f"{hm} {meridiem}".strip()


def _format_window_time_range(start_iso: str, end_iso: str) -> str:
    start_dt = datetime.fromisoformat(start_iso)
    end_dt = datetime.fromisoformat(end_iso)
    s_hm, s_mer = _format_clock_parts(start_dt.hour, start_dt.minute)
    e_hm, e_mer = _format_clock_parts(end_dt.hour, end_dt.minute)
    if s_mer and s_mer == e_mer:
        return f"{s_hm}–{e_hm} {e_mer}"
    start_str = f"{s_hm} {s_mer}".strip()
    end_str = f"{e_hm} {e_mer}".strip()
    return f"{start_str}–{end_str}"


def _format_cutoff_time(hhmm: str) -> str:
    hour_str, minute_str = hhmm.split(":", 1)
    hour = int(hour_str)
    minute = int(minute_str)
    if minute == 0 and hour == 12:
        return "noon"
    if minute == 0 and hour == 0:
        return "midnight"
    meridiem = "a.m." if hour < 12 else "p.m."
    hour_12 = 12 if hour % 12 == 0 else hour % 12
    return f"{hour_12} {meridiem}" if minute == 0 else f"{hour_12}:{minute:02d} {meridiem}"


def _format_metrics(metrics: dict[str, Any]) -> str:
    precip = float(metrics.get("total_precip_in", 0.0))
    precip_str = "<0.01 in" if 0.0 < precip < 0.005 else f"{precip:.2f} in"
    prob_str = f"{_format_number(float(metrics.get('max_precip_prob', 0.0)), 0)}%"
    wind_str = f"{_format_number(float(metrics.get('avg_wind_mph', 0.0)), 1)} mph"
    gust_str = f"{_format_number(float(metrics.get('max_gust_mph', 0.0)), 1)} mph"
    cloud_str = f"{_format_number(float(metrics.get('avg_cloud_cover_pct', 0.0)), 1)}%"
    return (
        f"{prob_str} peak rain probability, "
        f"{precip_str} total rain, "
        f"{wind_str} average wind, "
        f"{gust_str} peak gusts, "
        f"{cloud_str} avg cloud cover"
    )


def enrich_booking_links(
    result: dict[str, Any],
    catalog: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return validated booking link entries keyed strictly by canonical `course_id`.

    Never parses model text or matches display names. Missing or malformed URLs
    are omitted without affecting the weather result.
    """
    if "error" in result:
        return []

    entries: list[tuple[str, str, bool]] = []
    if "ranked_courses" in result:
        for entry in result.get("ranked_courses", []):
            course_id = entry.get("course_id")
            if not isinstance(course_id, str) or not course_id:
                continue
            if not entry.get("best_window"):
                continue
            is_fallback = not bool(entry.get("qualified", False))
            entries.append((str(entry.get("course", course_id)), course_id, is_fallback))
    else:
        course_id = result.get("course_id")
        if isinstance(course_id, str) and course_id:
            status = result.get("status")
            if status == "ok" and result.get("windows"):
                entries.append((str(result.get("course", course_id)), course_id, False))
            elif status == "fallback" and (result.get("fallback") or {}).get("window"):
                entries.append((str(result.get("course", course_id)), course_id, True))

    if not entries:
        return []

    courses = catalog if catalog is not None else load_courses(DEFAULT_COURSES_PATH)
    catalog_by_id = {
        course["id"]: course for course in courses if isinstance(course.get("id"), str)
    }

    links: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for course_name, course_id, is_fallback in entries:
        if course_id in seen_ids:
            continue
        course_record = catalog_by_id.get(course_id)
        if not course_record:
            continue
        valid_url = validate_booking_url(course_record.get("booking_url"))
        if valid_url is None:
            continue
        seen_ids.add(course_id)
        links.append(
            {
                "course_id": course_id,
                "course": course_name,
                "url": valid_url,
                "is_fallback": is_fallback,
            }
        )
    return links


def format_booking_links(
    result: dict[str, Any],
    catalog: list[dict[str, Any]] | None = None,
) -> str:
    """Render verified booking links from courses.json for courses with a weather window.

    Keyed strictly by canonical `course_id` from the structured tool result, never
    by parsing model text or matching display names. Missing or malformed URLs are
    omitted without affecting the weather result.
    """
    links = enrich_booking_links(result, catalog=catalog)
    if not links:
        return ""

    lines: list[str] = []
    for link in links:
        if link["is_fallback"]:
            lines.append(
                f"- {link['course']} (unqualified fallback — check availability only, "
                f"not a recommendation to book): Check tee-time availability — {link['url']}"
            )
        else:
            lines.append(f"- {link['course']}: Check tee-time availability — {link['url']}")
    return "\n".join(["Booking links:", *lines])


def format_single_course_fallback(
    result: dict[str, Any],
    catalog: list[dict[str, Any]] | None = None,
) -> str:
    """Deterministically render a single-course unqualified fallback result in Python."""
    course = result.get("course", "")
    target_date = result.get("date", "")
    holes = result.get("holes", 18)
    duration_hours = result.get("estimated_duration_hours", 4)
    finish_by = result.get("finish_by")
    cutoff_label = _format_cutoff_time(finish_by) if isinstance(finish_by, str) and ":" in finish_by else finish_by
    fb = result.get("fallback") or {}
    bw = fb.get("window") or {}
    metrics = bw.get("metrics") or {}

    lines: list[str] = [
        f"No {holes}-hole (estimated {duration_hours}-hour) window qualified on {target_date} for {course}."
    ]
    if bw.get("start_time") and bw.get("end_time"):
        win_range = _format_window_time_range(bw["start_time"], bw["end_time"])
        lines.append(
            f"- {course} (unqualified fallback {win_range}): {_format_metrics(metrics)}."
        )
    else:
        lines.append(f"- {course}: {_format_metrics(metrics)}.")

    if cutoff_label:
        cutoff_relation = "fits"
        if bw.get("end_time") and isinstance(finish_by, str) and ":" in finish_by:
            end_dt = datetime.fromisoformat(bw["end_time"])
            end_minutes = end_dt.hour * 60 + end_dt.minute
            cutoff_h, cutoff_m = (int(part) for part in finish_by.split(":", 1))
            if end_minutes < cutoff_h * 60 + cutoff_m:
                cutoff_relation = "finishes before"
        lines.append(
            f"The fallback {cutoff_relation} your {cutoff_label} cutoff, "
            "but it does not meet your weather preferences."
        )
    else:
        lines.append("This is an unqualified fallback window that does not meet your weather preferences.")

    booking_section = format_booking_links(result, catalog=catalog)
    if booking_section:
        lines.append("")
        lines.append(booking_section)
    return "\n".join(lines)


def format_favorites_comparison(
    result: dict[str, Any],
    catalog: list[dict[str, Any]] | None = None,
) -> str:
    """Deterministically render a favorites compare_golf_weather result in Python."""
    if "error" in result:
        return str(result["error"])

    status = result.get("status")
    target_date = result.get("date", "")
    holes = result.get("holes", 18)
    duration_hours = result.get("estimated_duration_hours", 4)
    finish_by = result.get("finish_by")
    cutoff_label = _format_cutoff_time(finish_by) if isinstance(finish_by, str) and ":" in finish_by else finish_by
    ranked_courses = result.get("ranked_courses", [])

    lines: list[str] = []
    if status == "fallback":
        lines.append(
            f"No {holes}-hole (estimated {duration_hours}-hour) window qualified on {target_date} "
            f"for any of the {len(ranked_courses)} favorite course(s) checked."
        )
        window_pairs = {
            (c["best_window"]["start_time"], c["best_window"]["end_time"])
            for c in ranked_courses
            if c.get("best_window")
        }
        shared_range: str | None = None
        if len(window_pairs) == 1:
            start_iso, end_iso = next(iter(window_pairs))
            shared_range = _format_window_time_range(start_iso, end_iso)
            lines.append(
                f"Shared unqualified fallback window (estimated {duration_hours} hours): {shared_range}"
            )
        for entry in ranked_courses:
            bw = entry.get("best_window") or {}
            metrics = bw.get("metrics") or {}
            prefix = f"- {entry['course']}"
            if shared_range is None and bw.get("start_time") and bw.get("end_time"):
                win_range = _format_window_time_range(bw["start_time"], bw["end_time"])
                lines.append(f"{prefix} (unqualified fallback {win_range}): {_format_metrics(metrics)}.")
            else:
                lines.append(f"{prefix}: {_format_metrics(metrics)}.")
        if cutoff_label:
            lines.append(
                f"These unqualified fallback windows fit the {cutoff_label} cutoff "
                "but miss your weather preferences."
            )
        else:
            lines.append("These are unqualified fallback windows that miss your weather preferences.")
    elif status == "ok":
        lines.append(
            f"Best weather among your {len(ranked_courses)} favorite course(s) checked on {target_date} "
            f"({holes} holes, estimated {duration_hours} hours): {result.get('winner')}."
        )
        for entry in ranked_courses:
            bw = entry.get("best_window") or {}
            win_range = (
                _format_window_time_range(bw["start_time"], bw["end_time"])
                if bw.get("start_time") and bw.get("end_time")
                else "n/a"
            )
            label = "qualifying" if entry.get("qualified") else "unqualified fallback"
            metrics = bw.get("metrics") or {}
            lines.append(f"- {entry['course']} ({label} {win_range}): {_format_metrics(metrics)}.")
        if cutoff_label:
            lines.append(f"All shown windows fit the {cutoff_label} cutoff.")
    elif status == "tie":
        tied = ", ".join(result.get("tied_courses", []))
        lines.append(
            f"Exact tie among your favorite courses on {target_date} "
            f"({holes} holes, estimated {duration_hours} hours): {tied}."
        )
        for entry in ranked_courses:
            bw = entry.get("best_window") or {}
            win_range = (
                _format_window_time_range(bw["start_time"], bw["end_time"])
                if bw.get("start_time") and bw.get("end_time")
                else "n/a"
            )
            label = "qualifying" if entry.get("qualified") else "unqualified fallback"
            metrics = bw.get("metrics") or {}
            lines.append(f"- {entry['course']} ({label} {win_range}): {_format_metrics(metrics)}.")
        if cutoff_label:
            lines.append(f"All shown windows fit the {cutoff_label} cutoff.")
    elif status == "schedule_conflict":
        cutoff_text = f" finishing by {cutoff_label}" if cutoff_label else ""
        lines.append(
            f"Schedule conflict: no hourly tee-off window fits a {holes}-hole "
            f"(estimated {duration_hours}-hour) round{cutoff_text} on {target_date}."
        )
    else:
        lines.append(f"No checked favorite course had usable forecast data for {target_date}.")

    for item in result.get("schedule_conflicts", []):
        lines.append(f"Schedule conflict — {item['course']}: {item['reason']}")
    for item in result.get("insufficient_data", []):
        lines.append(f"Insufficient data — {item['course']}: {item['reason']}")
    for item in result.get("forecast_failures", []):
        lines.append(f"Forecast failure — {item['course']}: {item['error']}")
    booking_section = format_booking_links(result, catalog=catalog)
    if booking_section:
        lines.append("")
        lines.append(booking_section)
    return "\n".join(lines)


def _build_comparison_summary(
    comparison: dict[str, Any],
    holes: int = 18,
    duration_hours: int = 4,
    finish_by: str | None = None,
) -> str:
    """Build a concise, deterministic summary scoped to successfully checked courses."""
    checked = len(comparison["ranked_courses"])
    status = comparison["status"]
    if status == "ok":
        return (
            f"Best weather among {checked} successfully checked course(s): "
            f"{comparison['winner']}."
        )
    if status == "tie":
        tied = ", ".join(comparison["tied_courses"])
        return (
            f"Exact tie among the top qualifying courses checked ({checked} total): "
            f"{tied}."
        )
    if status == "fallback":
        cutoff_clause = (
            f" All shown unqualified fallback windows finish by {finish_by}, "
            "but none meet your weather preferences."
            if finish_by
            else " Any shown windows are unqualified fallbacks."
        )
        return (
            f"No {holes}-hole (estimated {duration_hours}-hour) window qualified at any of the "
            f"{checked} successfully checked course(s).{cutoff_clause}"
        )
    if status == "schedule_conflict":
        cutoff_text = f" finishing by {finish_by}" if finish_by else ""
        return (
            f"Schedule conflict: no hourly tee-off window fits a {holes}-hole "
            f"(estimated {duration_hours}-hour) round{cutoff_text} at the checked course(s)."
        )
    return "No checked course had usable forecast data; no winner can be selected."


def run_course_comparison(
    courses: list[str],
    date: str,
    holes: int = 18,
    finish_by: str | None = None,
    *,
    catalog: list[dict[str, Any]] | None = None,
    favorites_path: Path | None = None,
    fetch_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], bool, bool]:
    """Run a course comparison request without mutating module globals.

    Returns (result_dict, is_favorites, should_record_last_result).
    """
    if not isinstance(courses, list) or not courses:
        return {"error": "Provide a non-empty list of course names or aliases to compare."}, False, False

    is_favorites = any(_is_favorites_token(raw_course) for raw_course in courses)

    try:
        round_prefs, finish_by_label, schedule_conflict_reason = _build_round_prefs(
            holes=holes,
            finish_by=finish_by,
        )
        target_date = resolve_target_date(date)
        active_catalog = catalog if catalog is not None else load_courses(DEFAULT_COURSES_PATH)
    except ValueError as exc:
        return {"error": str(exc)}, is_favorites, is_favorites

    duration_hours = int(round_prefs["round_hours"])
    unique_courses: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    duplicates_removed: list[dict[str, str]] = []
    unresolved: list[dict[str, str]] = []

    if is_favorites:
        if len(courses) != 1:
            return {
                "error": (
                    "Pass ['favorites'] by itself to compare your saved favorite courses, "
                    "or pass explicit course names/aliases without 'favorites'."
                )
            }, True, True
        try:
            active_favorites_path = favorites_path if favorites_path is not None else DEFAULT_FAVORITES_PATH
            unique_courses = load_favorites(active_favorites_path, active_catalog)
        except ValueError as exc:
            return {"error": str(exc)}, True, True
    else:
        for raw_course in courses:
            if not isinstance(raw_course, str) or not raw_course.strip():
                unresolved.append({"query": str(raw_course), "reason": "Empty course name."})
                continue
            if "://" in raw_course:
                unresolved.append({"query": raw_course, "reason": "Pass a course name or alias, not a URL."})
                continue
            try:
                resolved = resolve_course(raw_course, active_catalog)
            except KeyError as exc:
                unresolved.append({"query": raw_course, "reason": str(exc)})
                continue
            course_id = resolved["id"]
            if course_id in seen_ids:
                duplicates_removed.append({"query": raw_course, "canonical_course": resolved["name"]})
                continue
            seen_ids.add(course_id)
            unique_courses.append(resolved)

    if len(unique_courses) > MAX_COMPARISON_COURSES:
        names = [c["name"] for c in unique_courses]
        result: dict[str, Any] = {
            "status": "too_many_courses",
            "date": target_date,
            "error": (
                f"Found {len(unique_courses)} unique courses ({', '.join(names)}). "
                f"Please narrow the list to at most {MAX_COMPARISON_COURSES} courses."
            ),
            "requested_courses": names,
            "unresolved": unresolved,
            "duplicates_removed": duplicates_removed,
        }
        return result, is_favorites, False

    if schedule_conflict_reason is not None:
        schedule_conflicts = [
            {
                "course": resolved["name"],
                "location": resolved.get("location", ""),
                "reason": schedule_conflict_reason,
            }
            for resolved in unique_courses
        ]
        comparison: dict[str, Any] = {
            "status": "schedule_conflict" if schedule_conflicts else "no_usable_data",
            "winner": None,
            "tied_courses": [],
            "ranked_courses": [],
            "schedule_conflicts": schedule_conflicts,
            "insufficient_data": [],
            "date": target_date,
            "holes": holes,
            "estimated_duration_hours": duration_hours,
            "finish_by": finish_by_label,
            "unresolved": unresolved,
            "forecast_failures": [],
            "duplicates_removed": duplicates_removed,
        }
        comparison["summary"] = _build_comparison_summary(
            comparison,
            holes=holes,
            duration_hours=duration_hours,
            finish_by=finish_by_label,
        )
        return comparison, is_favorites, True

    active_fetch = fetch_fn if fetch_fn is not None else fetch_forecast
    course_entries: list[dict[str, Any]] = []
    forecast_failures: list[dict[str, str]] = []
    empty_day_insufficient: list[dict[str, str]] = []

    for resolved in unique_courses:
        try:
            hourly = active_fetch(resolved, start_date=target_date, end_date=target_date)
        except WeatherError as exc:
            forecast_failures.append({"course": resolved["name"], "error": str(exc)})
            continue
        day_hours = [hour for hour in hourly if hour["time"].startswith(target_date)]
        if not day_hours:
            empty_day_insufficient.append(
                {
                    "course": resolved["name"],
                    "location": resolved.get("location", ""),
                    "reason": f"No forecast hours available for {target_date}.",
                }
            )
            continue
        ranked = rank_rounds(day_hours, preferences=round_prefs)
        course_entries.append(
            {
                "course": resolved["name"],
                "course_id": resolved["id"],
                "location": resolved.get("location", ""),
                "ranked": ranked,
            }
        )

    comparison = compare_course_rounds(course_entries)
    comparison["date"] = target_date
    comparison["holes"] = holes
    comparison["estimated_duration_hours"] = duration_hours
    comparison["finish_by"] = finish_by_label
    comparison["insufficient_data"] = empty_day_insufficient + comparison["insufficient_data"]
    comparison["unresolved"] = unresolved
    comparison["forecast_failures"] = forecast_failures
    comparison["duplicates_removed"] = duplicates_removed
    comparison["summary"] = _build_comparison_summary(
        comparison,
        holes=holes,
        duration_hours=duration_hours,
        finish_by=finish_by_label,
    )
    return comparison, is_favorites, True


@tool
def compare_golf_weather(
    courses: list[str],
    date: str,
    holes: int = 18,
    finish_by: str | None = None,
) -> dict[str, Any]:
    """Compare up to three unique golf courses on the same date.

    Args:
        courses: List of course names, IDs, or aliases from courses.json (not URLs).
        date: Target date phrase passed through unchanged (YYYY-MM-DD, 'today', 'tomorrow', or 'this <weekday>').
        holes: Number of holes to plan for: 9 (estimated 2 hours) or 18 (estimated 4 hours; default: 18).
        finish_by: Optional same-day San Diego local finish-by time (e.g. '4 p.m.', '4:30 PM', or '16:00').
    """
    result, is_favorites, should_record = run_course_comparison(
        courses=courses,
        date=date,
        holes=holes,
        finish_by=finish_by,
    )
    if should_record:
        _record_tool_result(result, is_favorites=is_favorites)
    if _DEBUG and "status" in result and result.get("status") != "schedule_conflict":
        print(
            f"[DEBUG tool input] courses={courses!r} date={date!r} "
            f"holes={holes!r} finish_by={finish_by!r}",
            file=sys.stderr,
        )
        print(f"[DEBUG tool output] {result}", file=sys.stderr)
    return result


def _validate_local_ollama_host(host: str) -> str:
    parsed = urlparse(host)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in LOCAL_OLLAMA_HOSTS:
        raise RuntimeError(
            f"Refusing non-local Ollama host {host!r}; expected one of {sorted(LOCAL_OLLAMA_HOSTS)}."
        )
    return host


def _strip_thinking(text: str) -> str:
    """Drop reasoning text up through a closing </think> tag if a model emits it in content."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    return text.strip()


def build_agent(
    model_id: str | None = None,
    host: str | None = None,
) -> Any:
    """Create a Strands Agent explicitly configured for local Ollama."""
    if Agent is None or OllamaModel is None:
        raise RuntimeError(
            "Strands/Ollama dependencies are not installed. "
            "Install them with: pip install strands-agents ollama"
        )
    resolved_host = _validate_local_ollama_host(host or os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST))
    model = OllamaModel(
        host=resolved_host,
        model_id=model_id or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        additional_args={"think": False},
    )
    system_prompt = _build_system_prompt()
    return Agent(
        model=model,
        tools=[get_golf_weather, compare_golf_weather],
        system_prompt=system_prompt,
        callback_handler=None,
    )


def run_agent_request(
    prompt: str,
    *,
    model_id: str | None = None,
    host: str | None = None,
) -> dict[str, Any]:
    """Run one Strands + Ollama prompt with request-scoped tool result capture.

    Does not read or write module-level `_LAST_TOOL_RESULT` or
    `_LAST_FAVORITES_RESULT`, so concurrent web requests remain isolated.
    """
    capture: dict[str, Any] = {
        "last_tool_result": None,
        "last_favorites_result": None,
    }
    token = _CAPTURE_CTX.set(capture)
    try:
        agent = build_agent(model_id=model_id, host=host)
        response_text = _strip_thinking(str(agent(prompt)))
    finally:
        _CAPTURE_CTX.reset(token)
    return {
        "response_text": response_text,
        "last_tool_result": capture["last_tool_result"],
        "last_favorites_result": capture["last_favorites_result"],
    }


_REQUIRED_PREF_NUMBERS = (
    "max_precip_in_per_hour",
    "max_precip_total_in",
    "max_precip_prob",
    "max_wind_mph",
    "max_gust_mph",
    "max_cloud_cover_pct",
)
_REQUIRED_SAVED_ROUND_KEYS = (
    "course_id",
    "course_name",
    "date",
    "start_time",
    "end_time",
    "holes",
    "finish_by",
    "preferences",
)


_BASELINE_METRIC_KEYS = (
    "total_precip_in",
    "max_precip_in_per_hour",
    "max_precip_prob",
    "avg_wind_mph",
    "max_gust_mph",
    "avg_cloud_cover_pct",
)
_METRIC_COMPARISON_SPECS = (
    # (metric_key, pref_key, label, unit, default_decimals, precise_decimals)
    ("max_precip_in_per_hour", "max_precip_in_per_hour", "Max hourly rain", " in", 2, 4),
    ("total_precip_in", "max_precip_total_in", "Total rain", " in", 2, 4),
    ("max_precip_prob", "max_precip_prob", "Rain probability", "%", 0, 2),
    ("avg_wind_mph", "max_wind_mph", "Avg wind", " mph", 1, 2),
    ("max_gust_mph", "max_gust_mph", "Peak gusts", " mph", 0, 2),
    ("avg_cloud_cover_pct", "max_cloud_cover_pct", "Cloud cover", "%", 0, 2),
)


def _format_comparison_value(value: float, unit: str, decimals: int, *, precise: bool = False) -> str:
    if unit == " in" and not precise and decimals == 2:
        if 0 < value < 0.005:
            return "<0.01 in"
        return f"{value:.2f} in"
    formatted = f"{value:.{decimals}f}"
    if precise and "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return f"{formatted}{unit}"


def summarize_saved_round_changes(
    baseline_metrics: dict[str, Any],
    current_metrics: dict[str, Any],
    preferences: dict[str, Any],
) -> list[str]:
    """Compare baseline and current window metrics using exact evaluate_round_window() rules.

    Threshold crossings use strict `>` matching `_evaluate_indexed_window()` and are
    returned before ordinary changes. Ordinary changes that display identically at
    default precision are omitted; threshold crossings escalate precision when needed
    so they never display contradictory equal values.
    """
    crossings: list[str] = []
    ordinary: list[str] = []

    for metric_key, pref_key, label, unit, default_dec, precise_dec in _METRIC_COMPARISON_SPECS:
        saved_raw = baseline_metrics.get(metric_key)
        curr_raw = current_metrics.get(metric_key)
        limit_raw = preferences.get(pref_key)
        if not (_is_finite_number(saved_raw) and _is_finite_number(curr_raw) and _is_finite_number(limit_raw)):
            continue
        saved_val = float(saved_raw)
        curr_val = float(curr_raw)
        limit_val = float(limit_raw)

        saved_default = _format_comparison_value(saved_val, unit, default_dec)
        curr_default = _format_comparison_value(curr_val, unit, default_dec)

        if saved_val <= limit_val < curr_val:
            limit_default = _format_comparison_value(limit_val, unit, default_dec)
            if saved_default == curr_default or curr_default == limit_default:
                saved_str = _format_comparison_value(saved_val, unit, precise_dec, precise=True)
                curr_str = _format_comparison_value(curr_val, unit, precise_dec, precise=True)
                limit_str = _format_comparison_value(limit_val, unit, precise_dec, precise=True)
            else:
                saved_str, curr_str, limit_str = saved_default, curr_default, limit_default
            crossings.append(f"{label}: {saved_str} → {curr_str} (crossed max {limit_str})")
        elif saved_default != curr_default:
            ordinary.append(f"{label}: {saved_default} → {curr_default}")

    return crossings + ordinary


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _parse_start_time_hhmm(start_time: str) -> tuple[int, int]:
    """Parse an exact-hour local start time in HH:MM format (e.g. '10:00')."""
    if isinstance(start_time, bool) or not isinstance(start_time, str):
        raise ValueError("start_time must be an exact hour in HH:MM format (for example: '10:00').")
    cleaned = start_time.strip()
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", cleaned)
    if not match:
        raise ValueError(
            f"Invalid start_time {start_time!r}; use exact-hour 24-hour HH:MM format (for example: '10:00')."
        )
    hour, minute = int(match.group(1)), int(match.group(2))
    if not (0 <= hour <= 23 and minute == 0):
        raise ValueError(
            f"Invalid start_time {start_time!r}; start time must be on the hour (for example: '10:00')."
        )
    return hour, minute


def _atomic_write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    """Write JSON atomically in the target directory so failures preserve existing files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def save_round(
    course: str,
    date: str,
    *,
    holes: int = 18,
    finish_by: str | None = None,
    start_time: str | None = None,
    saved_round_path: Path | None = None,
    catalog: list[dict[str, Any]] | None = None,
    fetch_fn: Callable[..., list[dict[str, Any]]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Save one qualifying round window locally without invoking Ollama.

    Never creates or overwrites saved_round.json unless the chosen window qualifies.
    """
    if "://" in course:
        return {"error": "Pass a course name or alias, not a URL."}

    try:
        round_prefs, finish_by_label, schedule_conflict_reason = _build_round_prefs(
            holes=holes,
            finish_by=finish_by,
        )
        requested_hour: int | None = None
        if start_time is not None:
            requested_hour, _ = _parse_start_time_hhmm(start_time)
        target_date = resolve_target_date(date, now=now)
        active_catalog = catalog if catalog is not None else load_courses(DEFAULT_COURSES_PATH)
        resolved = resolve_course(course, active_catalog)
    except (KeyError, ValueError) as exc:
        return {"error": str(exc)}

    if schedule_conflict_reason is not None:
        return {"error": schedule_conflict_reason}

    active_fetch = fetch_fn if fetch_fn is not None else fetch_forecast
    try:
        hourly = active_fetch(resolved, start_date=target_date, end_date=target_date)
    except WeatherError as exc:
        return {"error": f"Forecast unavailable: {exc}"}

    day_hours = [hour for hour in hourly if hour["time"].startswith(target_date)]
    if not day_hours:
        return {"error": f"Forecast incomplete: no forecast hours available for {target_date}."}

    merged_prefs = merge_round_preferences(round_prefs)
    ranked = rank_rounds(day_hours, preferences=merged_prefs)
    if ranked["status"] != "ok" or not ranked["windows"]:
        fallback = ranked.get("fallback") or {}
        explanation = fallback.get("explanation") or f"No qualifying window found for {target_date}."
        return {"error": f"Round not saved because no window qualified: {explanation}"}

    chosen: dict[str, Any] | None = None
    if requested_hour is None:
        chosen = ranked["windows"][0]
    else:
        for window in ranked["windows"]:
            win_start = datetime.fromisoformat(window["start_time"])
            if win_start.hour == requested_hour and win_start.minute == 0:
                chosen = window
                break
        if chosen is None:
            return {
                "error": (
                    f"Round not saved: the {requested_hour:02d}:00 window on {target_date} "
                    f"for {resolved['name']} does not qualify."
                )
            }

    saved_at = (now.astimezone(LOCAL_TZ) if now is not None else datetime.now(LOCAL_TZ)).isoformat()
    payload: dict[str, Any] = {
        "course_id": resolved["id"],
        "course_name": resolved["name"],
        "date": target_date,
        "start_time": chosen["start_time"],
        "end_time": chosen["end_time"],
        "holes": holes,
        "finish_by": finish_by_label,
        "preferences": merged_prefs,
        "baseline_metrics": dict(chosen["metrics"]),
        "saved_at": saved_at,
    }
    target_path = saved_round_path if saved_round_path is not None else DEFAULT_SAVED_ROUND_PATH
    try:
        _atomic_write_json(target_path, payload)
    except OSError as exc:
        return {"error": f"Could not write saved round to {target_path}: {exc}"}

    return {
        "status": "saved",
        "path": str(target_path),
        "saved_round": payload,
        "window": chosen,
    }


def _parse_saved_hour_iso(value: Any, field: str, tz: ZoneInfo) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Saved round field '{field}' must be a non-empty ISO-8601 timestamp string.")
    try:
        dt = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Saved round field '{field}' is not a valid ISO-8601 timestamp: {value!r}.") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    else:
        dt = dt.astimezone(tz)
    if dt.minute != 0 or dt.second != 0 or dt.microsecond != 0:
        raise ValueError(f"Saved round field '{field}' must be aligned to an exact hour: {value!r}.")
    return dt


def load_saved_round(
    path: Path,
    catalog: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and strictly validate a saved round file and its redundant fields."""
    save_hint = (
        "Save a qualifying round first with: "
        'python agent.py --save-round --course "<course>" --date YYYY-MM-DD'
    )
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ValueError(f"No saved round found at {path}. {save_hint}") from exc
    except OSError as exc:
        raise ValueError(f"Could not read saved round at {path}: {exc}. {save_hint}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in saved round {path}: {exc.msg}. {save_hint}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Saved round {path} must be a JSON object. {save_hint}")

    for key in _REQUIRED_SAVED_ROUND_KEYS:
        if key not in data:
            raise ValueError(f"Saved round {path} is missing required field '{key}'.")

    course_id = data["course_id"]
    if not isinstance(course_id, str) or not course_id.strip() or course_id != course_id.strip():
        raise ValueError(f"Invalid course_id {course_id!r} in saved round {path}.")
    catalog_by_id = {c["id"]: c for c in catalog if isinstance(c.get("id"), str)}
    resolved = catalog_by_id.get(course_id)
    if resolved is None:
        raise ValueError(f"Unknown course_id {course_id!r} in saved round {path}.")

    course_name = data["course_name"]
    if not isinstance(course_name, str) or course_name != resolved["name"]:
        raise ValueError(
            f"Saved round course_name {course_name!r} does not match canonical name "
            f"{resolved['name']!r} for course_id {course_id!r}."
        )

    saved_date = data["date"]
    if not isinstance(saved_date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", saved_date):
        raise ValueError(f"Saved round date {saved_date!r} must be in YYYY-MM-DD format.")
    try:
        dt_date.fromisoformat(saved_date)
    except ValueError as exc:
        raise ValueError(f"Saved round date {saved_date!r} is not a valid calendar date.") from exc

    holes = data["holes"]
    if isinstance(holes, bool) or not isinstance(holes, int) or holes not in HOLE_DURATIONS:
        raise ValueError(f"Saved round holes must be 9 or 18, got {holes!r}.")

    prefs = data["preferences"]
    if not isinstance(prefs, dict):
        raise ValueError("Saved round 'preferences' must be a JSON object.")
    for key in DEFAULT_ROUND_PREFERENCES:
        if key not in prefs:
            raise ValueError(f"Saved round preferences missing required field '{key}'.")

    round_hours = prefs["round_hours"]
    if isinstance(round_hours, bool) or not isinstance(round_hours, int) or round_hours != HOLE_DURATIONS[holes]:
        raise ValueError(
            f"Saved round preferences.round_hours ({round_hours!r}) is inconsistent with holes ({holes})."
        )

    tz_name = prefs["timezone"]
    if tz_name != DEFAULT_ROUND_PREFERENCES["timezone"]:
        raise ValueError(
            f"Saved round preferences.timezone must be {DEFAULT_ROUND_PREFERENCES['timezone']!r}, got {tz_name!r}."
        )
    tz = ZoneInfo(str(tz_name))

    start_hour = prefs["start_hour"]
    end_hour = prefs["end_hour"]
    if (
        isinstance(start_hour, bool)
        or not isinstance(start_hour, int)
        or isinstance(end_hour, bool)
        or not isinstance(end_hour, int)
        or not (0 <= start_hour < end_hour <= 24)
    ):
        raise ValueError(
            f"Saved round preferences start_hour/end_hour ({start_hour!r}, {end_hour!r}) are invalid."
        )

    for key in _REQUIRED_PREF_NUMBERS:
        if not _is_finite_number(prefs[key]):
            raise ValueError(f"Saved round preferences.{key} must be a finite number, got {prefs[key]!r}.")

    finish_by_minutes = prefs["finish_by_minutes"]
    finish_by = data["finish_by"]
    if finish_by is None:
        if finish_by_minutes is not None:
            raise ValueError(
                "Saved round finish_by is null, but preferences.finish_by_minutes is "
                f"{finish_by_minutes!r}."
            )
        cutoff_minutes = end_hour * 60
    else:
        parsed_minutes, parsed_label = parse_finish_by(finish_by)
        if finish_by != parsed_label:
            raise ValueError(
                f"Saved round finish_by {finish_by!r} must use canonical HH:MM format ({parsed_label!r})."
            )
        if isinstance(finish_by_minutes, bool) or not isinstance(finish_by_minutes, int) or finish_by_minutes != parsed_minutes:
            raise ValueError(
                f"Saved round preferences.finish_by_minutes ({finish_by_minutes!r}) "
                f"does not match finish_by ({finish_by!r})."
            )
        cutoff_minutes = parsed_minutes

    start_dt = _parse_saved_hour_iso(data["start_time"], "start_time", tz)
    end_dt = _parse_saved_hour_iso(data["end_time"], "end_time", tz)

    if start_dt.date().isoformat() != saved_date:
        raise ValueError(
            f"Saved round start_time ({data['start_time']}) does not match saved date ({saved_date})."
        )
    expected_end_dt = start_dt + timedelta(hours=round_hours)
    if end_dt != expected_end_dt:
        raise ValueError(
            f"Saved round end_time ({data['end_time']}) does not match start_time + {round_hours}h "
            f"({expected_end_dt.isoformat()})."
        )
    if start_dt.hour < start_hour:
        raise ValueError(
            f"Saved round start_time ({data['start_time']}) is before preferences.start_hour ({start_hour:02d}:00)."
        )
    if end_dt.date() != start_dt.date() or end_dt.hour * 60 + end_dt.minute > cutoff_minutes:
        raise ValueError(
            f"Saved round end_time ({data['end_time']}) exceeds the saved cutoff ({cutoff_minutes // 60:02d}:{cutoff_minutes % 60:02d})."
        )

    baseline_metrics = data.get("baseline_metrics")
    if baseline_metrics is not None:
        if not isinstance(baseline_metrics, dict):
            raise ValueError("Saved round 'baseline_metrics' must be a JSON object or null.")
        for key in _BASELINE_METRIC_KEYS:
            if key not in baseline_metrics or not _is_finite_number(baseline_metrics[key]):
                raise ValueError(
                    f"Saved round baseline_metrics.{key} must be a finite number."
                )

    return data, resolved


def recheck_saved_round(
    *,
    saved_round_path: Path | None = None,
    catalog: list[dict[str, Any]] | None = None,
    fetch_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Recheck the exact saved round window using fresh Open-Meteo data and saved preferences.

    Never ranks windows or substitutes a different recommendation.
    """
    active_path = saved_round_path if saved_round_path is not None else DEFAULT_SAVED_ROUND_PATH
    try:
        active_catalog = catalog if catalog is not None else load_courses(DEFAULT_COURSES_PATH)
        saved, resolved = load_saved_round(active_path, active_catalog)
    except ValueError as exc:
        return {
            "status": "no_saved_round",
            "exit_code": 1,
            "error": str(exc),
        }

    baseline_metrics = saved.get("baseline_metrics")
    has_baseline = baseline_metrics is not None

    active_fetch = fetch_fn if fetch_fn is not None else fetch_forecast
    target_date = saved["date"]
    try:
        hourly = active_fetch(resolved, start_date=target_date, end_date=target_date)
    except WeatherError as exc:
        return {
            "status": "forecast_unavailable",
            "exit_code": 1,
            "course": saved["course_name"],
            "course_id": saved["course_id"],
            "date": target_date,
            "start_time": saved["start_time"],
            "end_time": saved["end_time"],
            "holes": saved["holes"],
            "finish_by": saved["finish_by"],
            "has_baseline": has_baseline,
            "changes": [],
            "error": str(exc),
        }

    day_hours = [hour for hour in hourly if hour["time"].startswith(target_date)]
    if not day_hours:
        return {
            "status": "forecast_incomplete",
            "exit_code": 1,
            "course": saved["course_name"],
            "course_id": saved["course_id"],
            "date": target_date,
            "start_time": saved["start_time"],
            "end_time": saved["end_time"],
            "holes": saved["holes"],
            "finish_by": saved["finish_by"],
            "has_baseline": has_baseline,
            "changes": [],
            "reasons": [f"No forecast hours available for {target_date}."],
        }

    evaluated = evaluate_round_window(
        day_hours,
        saved["start_time"],
        preferences=saved["preferences"],
    )
    if not evaluated["complete"]:
        return {
            "status": "forecast_incomplete",
            "exit_code": 1,
            "course": saved["course_name"],
            "course_id": saved["course_id"],
            "date": target_date,
            "start_time": evaluated["start_time"],
            "end_time": evaluated["end_time"],
            "holes": saved["holes"],
            "finish_by": saved["finish_by"],
            "has_baseline": has_baseline,
            "changes": [],
            "reasons": evaluated["reasons"],
        }

    changes = (
        summarize_saved_round_changes(
            baseline_metrics,
            evaluated["metrics"],
            saved["preferences"],
        )
        if has_baseline
        else []
    )

    if evaluated["qualified"]:
        return {
            "status": "still_qualifies",
            "exit_code": 0,
            "course": saved["course_name"],
            "course_id": saved["course_id"],
            "date": target_date,
            "start_time": evaluated["start_time"],
            "end_time": evaluated["end_time"],
            "holes": saved["holes"],
            "finish_by": saved["finish_by"],
            "metrics": evaluated["metrics"],
            "reasons": evaluated["reasons"],
            "has_baseline": has_baseline,
            "changes": changes,
        }

    return {
        "status": "no_longer_qualifies",
        "exit_code": 0,
        "course": saved["course_name"],
        "course_id": saved["course_id"],
        "date": target_date,
        "start_time": evaluated["start_time"],
        "end_time": evaluated["end_time"],
        "holes": saved["holes"],
        "finish_by": saved["finish_by"],
        "metrics": evaluated["metrics"],
        "reasons": evaluated["reasons"],
        "has_baseline": has_baseline,
        "changes": changes,
    }


def format_save_round_result(result: dict[str, Any]) -> str:
    """Format a successful save_round() result for CLI output."""
    saved = result["saved_round"]
    win_range = _format_window_time_range(saved["start_time"], saved["end_time"])
    metrics = (result.get("window") or {}).get("metrics") or {}
    cutoff_clause = (
        f", finish by {_format_cutoff_time(saved['finish_by'])}"
        if saved.get("finish_by")
        else ""
    )
    return "\n".join(
        [
            f"Saved qualifying round to {result['path']}:",
            f"- {saved['course_name']} on {saved['date']} ({saved['holes']} holes, {win_range}{cutoff_clause})",
            f"- Forecast: {_format_metrics(metrics)}.",
        ]
    )


def _format_changes_since_saved_line(result: dict[str, Any]) -> str:
    if result.get("has_baseline") is False:
        return "Changes since saved: no saved baseline; showing fresh forecast only."
    changes = result.get("changes") or []
    if changes:
        return f"Changes since saved: {'; '.join(changes)}."
    return "Changes since saved: none at display precision."


def format_recheck_result(result: dict[str, Any]) -> str:
    """Format a recheck_saved_round() result deterministically in Python."""
    status = result.get("status")
    if status == "no_saved_round":
        return f"No saved round to recheck: {result.get('error', '')}"

    course = result.get("course", "")
    target_date = result.get("date", "")
    holes = result.get("holes", 18)
    win_range = _format_window_time_range(result["start_time"], result["end_time"])
    finish_by = result.get("finish_by")
    cutoff_clause = (
        f", finish by {_format_cutoff_time(finish_by)}"
        if isinstance(finish_by, str) and ":" in finish_by
        else ""
    )
    header = f"{course} on {target_date} ({holes} holes, {win_range}{cutoff_clause})"

    if status == "still_qualifies":
        metrics = result.get("metrics") or {}
        return "\n".join(
            [
                f"Still qualifies: {header}.",
                f"Fresh forecast: {_format_metrics(metrics)}.",
                _format_changes_since_saved_line(result),
            ]
        )

    if status == "no_longer_qualifies":
        metrics = result.get("metrics") or {}
        reasons = "; ".join(result.get("reasons") or [])
        return "\n".join(
            [
                f"No longer qualifies: {header}.",
                f"Fresh forecast: {_format_metrics(metrics)}.",
                f"Reasons: {reasons}.",
                _format_changes_since_saved_line(result),
                "No alternative window was ranked or substituted.",
            ]
        )

    if status == "forecast_unavailable":
        return "\n".join(
            [
                f"Forecast unavailable for saved round: {header}.",
                f"Error: {result.get('error', 'unknown error')}",
            ]
        )

    reasons = "; ".join(result.get("reasons") or [])
    return "\n".join(
        [
            f"Forecast incomplete for saved round: {header}.",
            f"Missing data: {reasons}.",
            "Missing data is never treated as qualifying; no alternative window was substituted.",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Golf weather assistant (Strands + Ollama).")
    parser.add_argument("prompt", nargs="?", help="Question for the golf weather agent.")
    parser.add_argument("--model", help=f"Ollama model ID (default: {DEFAULT_OLLAMA_MODEL}).")
    parser.add_argument("--host", help=f"Ollama host URL (default: {DEFAULT_OLLAMA_HOST}).")
    parser.add_argument("--debug", action="store_true", help="Print tool input/output to stderr.")
    parser.add_argument(
        "--save-round",
        action="store_true",
        help="Fetch and save one qualifying round window locally to saved_round.json (no Ollama).",
    )
    parser.add_argument("--course", help="Course name, ID, or alias for --save-round.")
    parser.add_argument("--date", help="Date for --save-round (YYYY-MM-DD, today, tomorrow, or this <weekday>).")
    parser.add_argument("--holes", type=int, default=18, help="Hole count for --save-round: 9 or 18 (default: 18).")
    parser.add_argument("--finish-by", help="Optional same-day local finish-by cutoff for --save-round.")
    parser.add_argument("--start-time", help="Optional exact-hour start time (HH:MM) for --save-round.")
    parser.add_argument(
        "--recheck",
        action="store_true",
        help="Recheck the exact saved round window in saved_round.json using fresh Open-Meteo data (no Ollama).",
    )
    args = parser.parse_args(argv)

    if args.recheck and args.save_round:
        print("Error: --recheck and --save-round cannot be used together.", file=sys.stderr)
        return 1

    if args.recheck:
        if args.prompt or args.course or args.date or args.finish_by or args.start_time:
            print("Error: --recheck does not accept a prompt or --save-round options.", file=sys.stderr)
            return 1
        result = recheck_saved_round()
        stream = sys.stdout if result["exit_code"] == 0 else sys.stderr
        print(format_recheck_result(result), file=stream)
        return int(result["exit_code"])

    if args.save_round:
        if args.prompt:
            print("Error: --save-round does not accept a prompt.", file=sys.stderr)
            return 1
        if not args.course or not args.date:
            print("Error: --save-round requires both --course and --date.", file=sys.stderr)
            return 1
        result = save_round(
            course=args.course,
            date=args.date,
            holes=args.holes,
            finish_by=args.finish_by,
            start_time=args.start_time,
        )
        if "error" in result:
            print(f"Error: {result['error']}", file=sys.stderr)
            return 1
        print(format_save_round_result(result))
        return 0

    global _DEBUG, _LAST_FAVORITES_RESULT, _LAST_TOOL_RESULT
    _DEBUG = bool(args.debug)
    _LAST_FAVORITES_RESULT = None
    _LAST_TOOL_RESULT = None

    prompt = args.prompt or input("Ask about golf weather: ").strip()
    if not prompt:
        print("Error: prompt cannot be empty.", file=sys.stderr)
        return 1

    try:
        agent = build_agent(model_id=args.model, host=args.host)
        response_text = _strip_thinking(str(agent(prompt)))
        if _LAST_FAVORITES_RESULT is not None:
            print(format_favorites_comparison(_LAST_FAVORITES_RESULT))
        elif (
            _LAST_TOOL_RESULT is not None
            and _LAST_TOOL_RESULT.get("status") == "fallback"
            and "windows" in _LAST_TOOL_RESULT
        ):
            print(format_single_course_fallback(_LAST_TOOL_RESULT))
        else:
            booking_section = (
                format_booking_links(_LAST_TOOL_RESULT) if _LAST_TOOL_RESULT is not None else ""
            )
            if booking_section:
                print(f"{response_text}\n\n{booking_section}")
            else:
                print(response_text)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
