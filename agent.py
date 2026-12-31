"""Thin Strands + Ollama agent layer for golf-weather-assistant.

Exposes two read-only tools:
- `get_golf_weather(course, date, holes=18, finish_by=None)` for a single course.
- `compare_golf_weather(courses, date, holes=18, finish_by=None)` for comparing up to three unique courses on one date.

It resolves courses via `courses.json`, fetches hourly data through `weather.py`,
and ranks playable windows using pure-Python `ranking.py`.
"""

from __future__ import annotations

import argparse
from datetime import date as dt_date, datetime, timedelta
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Sequence
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from ranking import DEFAULT_ROUND_PREFERENCES, compare_course_rounds, rank_rounds
from weather import WeatherError, fetch_forecast, load_courses, resolve_course

try:
    from strands import Agent, tool
    from strands.models.ollama import OllamaModel
except ImportError:  # pragma: no cover - allows importing/testing tool without Strands installed
    Agent = None  # type: ignore[assignment]
    OllamaModel = None  # type: ignore[assignment]

    def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
        return fn


DEFAULT_COURSES_PATH = Path(__file__).resolve().parent / "courses.json"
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
    "Pass optional holes (9 for an estimated 2-hour round, 18 for an estimated 4-hour round; default 18) "
    "and finish_by (e.g. '4 p.m.', '4:30 PM', or '16:00') when the user specifies hole count or a finish-by time. "
    "If a tool returns an error asking for an explicit date, a narrower course list (at most 3), "
    "a valid hole count (9 or 18), or a clear finish-by time, relay that request clearly. "
    "Never invent weather values, dates, or aliases, and never imply a tee time is available to book. "
    "Follow the Python ordering verbatim, limit any recommendation to the courses successfully checked, "
    "report the selected hole count, tee-off time, estimated finish time (described as estimated), "
    "key weather reasons, and the finish-by cutoff when supplied. "
    "Keep schedule conflicts, unresolved courses, forecast failures, and insufficient data separate "
    "rather than ranking them as bad weather. "
    "If status is 'schedule_conflict', state clearly that no tee-off window fits the requested estimated duration and cutoff. "
    "If status is 'fallback', state explicitly that no window of the requested estimated duration qualified, "
    "label each suggested window as 'Unqualified fallback: <start>–<end>' (never 'Best window'), "
    "use unambiguous local times (e.g. '10:00 a.m.–noon', '11:00 a.m.–1:00 p.m.'), "
    "and when finish_by was supplied close with: "
    "'Both/All fallback windows finish by <cutoff>, but none/neither meets your weather preferences.' "
    "If status is 'tie', report the tied courses explicitly instead of picking one."
)
_DEBUG = False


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
    if "://" in course:
        return {"error": "Pass a course name or alias, not a URL."}

    try:
        round_prefs, finish_by_label, schedule_conflict_reason = _build_round_prefs(
            holes=holes,
            finish_by=finish_by,
        )
        target_date = resolve_target_date(date)
        courses = load_courses(DEFAULT_COURSES_PATH)
        resolved = resolve_course(course, courses)
    except (KeyError, ValueError) as exc:
        return {"error": str(exc)}

    duration_hours = int(round_prefs["round_hours"])
    if schedule_conflict_reason is not None:
        return {
            "course": resolved["name"],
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
        }

    try:
        hourly = fetch_forecast(resolved, start_date=target_date, end_date=target_date)
    except WeatherError as exc:
        return {"error": str(exc)}

    day_hours = [hour for hour in hourly if hour["time"].startswith(target_date)]
    if not day_hours:
        return {
            "course": resolved["name"],
            "date": target_date,
            "holes": holes,
            "estimated_duration_hours": duration_hours,
            "finish_by": finish_by_label,
            "windows": [],
            "error": f"No forecast hours available for {target_date}.",
        }

    ranked = rank_rounds(day_hours, preferences=round_prefs)
    result = {
        "course": resolved["name"],
        "location": resolved.get("location", ""),
        "date": target_date,
        "holes": holes,
        "estimated_duration_hours": duration_hours,
        "finish_by": finish_by_label,
        "status": ranked["status"],
        "windows": ranked["windows"][:5],
        "fallback": ranked["fallback"],
    }
    if _DEBUG:
        print(
            f"[DEBUG tool input] course={course!r} date={date!r} "
            f"holes={holes!r} finish_by={finish_by!r}",
            file=sys.stderr,
        )
        print(f"[DEBUG tool output] {result}", file=sys.stderr)
    return result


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
    if not isinstance(courses, list) or not courses:
        return {"error": "Provide a non-empty list of course names or aliases to compare."}

    try:
        round_prefs, finish_by_label, schedule_conflict_reason = _build_round_prefs(
            holes=holes,
            finish_by=finish_by,
        )
        target_date = resolve_target_date(date)
        catalog = load_courses(DEFAULT_COURSES_PATH)
    except ValueError as exc:
        return {"error": str(exc)}

    duration_hours = int(round_prefs["round_hours"])
    unique_courses: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    duplicates_removed: list[dict[str, str]] = []
    unresolved: list[dict[str, str]] = []

    for raw_course in courses:
        if not isinstance(raw_course, str) or not raw_course.strip():
            unresolved.append({"query": str(raw_course), "reason": "Empty course name."})
            continue
        if "://" in raw_course:
            unresolved.append({"query": raw_course, "reason": "Pass a course name or alias, not a URL."})
            continue
        try:
            resolved = resolve_course(raw_course, catalog)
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
        if _DEBUG:
            print(f"[DEBUG tool input] courses={courses!r} date={date!r}", file=sys.stderr)
            print(f"[DEBUG tool output] {result}", file=sys.stderr)
        return result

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
        return comparison

    course_entries: list[dict[str, Any]] = []
    forecast_failures: list[dict[str, str]] = []
    empty_day_insufficient: list[dict[str, str]] = []

    for resolved in unique_courses:
        try:
            hourly = fetch_forecast(resolved, start_date=target_date, end_date=target_date)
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

    if _DEBUG:
        print(
            f"[DEBUG tool input] courses={courses!r} date={date!r} "
            f"holes={holes!r} finish_by={finish_by!r}",
            file=sys.stderr,
        )
        print(f"[DEBUG tool output] {comparison}", file=sys.stderr)
    return comparison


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Golf weather assistant (Strands + Ollama).")
    parser.add_argument("prompt", nargs="?", help="Question for the golf weather agent.")
    parser.add_argument("--model", help=f"Ollama model ID (default: {DEFAULT_OLLAMA_MODEL}).")
    parser.add_argument("--host", help=f"Ollama host URL (default: {DEFAULT_OLLAMA_HOST}).")
    parser.add_argument("--debug", action="store_true", help="Print tool input/output to stderr.")
    args = parser.parse_args(argv)

    global _DEBUG
    _DEBUG = bool(args.debug)

    prompt = args.prompt or input("Ask about golf weather: ").strip()
    if not prompt:
        print("Error: prompt cannot be empty.", file=sys.stderr)
        return 1

    try:
        agent = build_agent(model_id=args.model, host=args.host)
        print(_strip_thinking(str(agent(prompt))))
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
