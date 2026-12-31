"""Thin Strands + Ollama agent layer for golf-weather-assistant.

Exposes two read-only tools:
- `get_golf_weather(course, date)` for a single course.
- `compare_golf_weather(courses, date)` for comparing up to three unique courses on one date.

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
MAX_COMPARISON_COURSES = 3
SYSTEM_PROMPT = (
    "You are a concise golf weather assistant. "
    "For one course, call get_golf_weather(course, date, round_hours=4, finish_by=None) with the course name/alias "
    "and the date phrase unchanged (YYYY-MM-DD, 'today', 'tomorrow', or 'this Saturday'). "
    "For comparing multiple courses on the same date, make one call to "
    "compare_golf_weather(courses, date, round_hours=4, finish_by=None) passing the date phrase unchanged; "
    "do not call get_golf_weather repeatedly to compare courses. "
    "Pass optional round_hours (default 4) and finish_by (e.g. '4 p.m.' or '16:00') when the user specifies "
    "how long they expect to play or when they need to finish. "
    "If a tool returns an error asking for an explicit date, a narrower course list (at most 3), "
    "or a valid round duration/finish-by time, relay that request clearly. "
    "Never invent weather values, dates, or aliases, and never imply a tee time is available to book. "
    "Follow the Python ordering verbatim, limit any recommendation to the courses successfully checked, "
    "include each course's best window start–end time and key weather reasons, "
    "and keep unresolved courses, forecast failures, and insufficient data separate rather than ranking them as bad weather. "
    "If status is 'fallback', state explicitly that no window of the requested duration qualified and label each suggested window as an unqualified fallback. "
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


def parse_finish_by_hour(finish_by: str | int) -> int:
    """Parse a whole-hour finish-by cutoff (e.g. '4 p.m.', '16:00', 16) into a 0-24 hour."""
    if isinstance(finish_by, bool):
        raise ValueError("finish_by must be a whole hour like '4 p.m.' or '16:00'.")
    if isinstance(finish_by, int):
        if 1 <= finish_by <= 24:
            return finish_by
        raise ValueError(f"Invalid finish_by hour {finish_by!r}; expected an hour between 1 and 24.")
    cleaned = re.sub(r"\s+", " ", str(finish_by).strip().lower()).rstrip(".?!")
    if not cleaned:
        raise ValueError("finish_by cannot be empty; use a whole hour like '4 p.m.' or '16:00'.")

    # Normalize 'p.m.' / 'a.m.' to 'pm' / 'am'.
    cleaned = cleaned.replace("p.m", "pm").replace("a.m", "am")
    match_12 = re.fullmatch(r"(\d{1,2})(?::00)?\s*(am|pm)", cleaned)
    if match_12:
        hour = int(match_12.group(1))
        meridiem = match_12.group(2)
        if not 1 <= hour <= 12:
            raise ValueError(f"Invalid finish_by time {finish_by!r}; use a whole hour like '4 p.m.' or '16:00'.")
        if meridiem == "am":
            return 0 if hour == 12 else hour
        return 12 if hour == 12 else hour + 12

    match_24 = re.fullmatch(r"(\d{1,2})(?::00)?", cleaned)
    if match_24:
        hour = int(match_24.group(1))
        if 1 <= hour <= 24:
            return hour

    raise ValueError(
        f"Unsupported finish_by time {finish_by!r}; please provide a whole hour like '4 p.m.' or '16:00'."
    )


def _build_round_prefs(round_hours: int = 4, finish_by: str | int | None = None) -> dict[str, Any]:
    """Validate optional round duration and finish-by cutoff, returning rank_rounds preferences."""
    if isinstance(round_hours, bool) or not isinstance(round_hours, int) or not 1 <= round_hours <= 12:
        raise ValueError(f"round_hours must be an integer between 1 and 12, got {round_hours!r}.")
    prefs: dict[str, Any] = {"round_hours": round_hours}
    start_hour = int(DEFAULT_ROUND_PREFERENCES["start_hour"])
    end_hour = int(DEFAULT_ROUND_PREFERENCES["end_hour"])
    if finish_by is not None and str(finish_by).strip() != "":
        end_hour = parse_finish_by_hour(finish_by)
        prefs["end_hour"] = end_hour
    if end_hour < start_hour + round_hours:
        raise ValueError(
            f"Cannot fit a {round_hours}-hour round starting at {start_hour:02d}:00 "
            f"and finishing by {end_hour:02d}:00."
        )
    return prefs


@tool
def get_golf_weather(
    course: str,
    date: str,
    round_hours: int = 4,
    finish_by: str | None = None,
) -> dict[str, Any]:
    """Get ranked tee-time windows and reasons for a golf course on a given date.

    Args:
        course: Course name, ID, or alias from courses.json (not a URL).
        date: Target date as YYYY-MM-DD, 'today', 'tomorrow', or 'this <weekday>' (America/Los_Angeles).
        round_hours: Expected round duration in whole hours (default: 4).
        finish_by: Optional finish-by cutoff as a whole hour (e.g. '4 p.m.' or '16:00').
    """
    if "://" in course:
        return {"error": "Pass a course name or alias, not a URL."}

    try:
        round_prefs = _build_round_prefs(round_hours=round_hours, finish_by=finish_by)
        target_date = resolve_target_date(date)
        courses = load_courses(DEFAULT_COURSES_PATH)
        resolved = resolve_course(course, courses)
        hourly = fetch_forecast(resolved, start_date=target_date, end_date=target_date)
    except (KeyError, ValueError, WeatherError) as exc:
        return {"error": str(exc)}

    day_hours = [hour for hour in hourly if hour["time"].startswith(target_date)]
    if not day_hours:
        return {
            "course": resolved["name"],
            "date": target_date,
            "round_hours": round_prefs["round_hours"],
            "finish_by_hour": round_prefs.get("end_hour", DEFAULT_ROUND_PREFERENCES["end_hour"]),
            "windows": [],
            "error": f"No forecast hours available for {target_date}.",
        }

    ranked = rank_rounds(day_hours, preferences=round_prefs)
    result = {
        "course": resolved["name"],
        "location": resolved.get("location", ""),
        "date": target_date,
        "round_hours": round_prefs["round_hours"],
        "finish_by_hour": round_prefs.get("end_hour", DEFAULT_ROUND_PREFERENCES["end_hour"]),
        "status": ranked["status"],
        "windows": ranked["windows"][:5],
        "fallback": ranked["fallback"],
    }
    if _DEBUG:
        print(
            f"[DEBUG tool input] course={course!r} date={date!r} "
            f"round_hours={round_hours!r} finish_by={finish_by!r}",
            file=sys.stderr,
        )
        print(f"[DEBUG tool output] {result}", file=sys.stderr)
    return result


def _build_comparison_summary(comparison: dict[str, Any], round_hours: int = 4) -> str:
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
        return (
            f"No {round_hours}-hour window qualified at any of the {checked} successfully checked course(s). "
            "Any shown windows are unqualified fallbacks."
        )
    return "No checked course had usable forecast data; no winner can be selected."


@tool
def compare_golf_weather(
    courses: list[str],
    date: str,
    round_hours: int = 4,
    finish_by: str | None = None,
) -> dict[str, Any]:
    """Compare up to three unique golf courses on the same date.

    Args:
        courses: List of course names, IDs, or aliases from courses.json (not URLs).
        date: Target date phrase passed through unchanged (YYYY-MM-DD, 'today', 'tomorrow', or 'this <weekday>').
        round_hours: Expected round duration in whole hours (default: 4).
        finish_by: Optional finish-by cutoff as a whole hour (e.g. '4 p.m.' or '16:00').
    """
    if not isinstance(courses, list) or not courses:
        return {"error": "Provide a non-empty list of course names or aliases to compare."}

    try:
        round_prefs = _build_round_prefs(round_hours=round_hours, finish_by=finish_by)
        target_date = resolve_target_date(date)
        catalog = load_courses(DEFAULT_COURSES_PATH)
    except ValueError as exc:
        return {"error": str(exc)}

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
    comparison["round_hours"] = round_prefs["round_hours"]
    comparison["finish_by_hour"] = round_prefs.get("end_hour", DEFAULT_ROUND_PREFERENCES["end_hour"])
    comparison["insufficient_data"] = empty_day_insufficient + comparison["insufficient_data"]
    comparison["unresolved"] = unresolved
    comparison["forecast_failures"] = forecast_failures
    comparison["duplicates_removed"] = duplicates_removed
    comparison["summary"] = _build_comparison_summary(comparison, round_hours=round_prefs["round_hours"])

    if _DEBUG:
        print(
            f"[DEBUG tool input] courses={courses!r} date={date!r} "
            f"round_hours={round_hours!r} finish_by={finish_by!r}",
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
