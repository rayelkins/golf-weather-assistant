"""Thin Strands + Ollama agent layer for golf-weather-assistant.

Exposes a single tool: `get_golf_weather(course, date)`.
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

from ranking import rank_rounds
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
SYSTEM_PROMPT = (
    "You are a concise golf weather assistant. "
    "Always call get_golf_weather with a course name/alias and a date (YYYY-MM-DD, 'today', 'tomorrow', "
    "or a weekday phrase like 'this Saturday') before answering. "
    "If the tool returns an error asking for an explicit date, ask the user for a YYYY-MM-DD date. "
    "Never invent weather values, dates, or aliases, and never imply a tee time is available to book. "
    "If status is 'fallback', state that no 4-hour window qualified and label the suggested window as an unqualified fallback."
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


@tool
def get_golf_weather(course: str, date: str) -> dict[str, Any]:
    """Get ranked tee-time windows and reasons for a golf course on a given date.

    Args:
        course: Course name, ID, or alias from courses.json (not a URL).
        date: Target date as YYYY-MM-DD, 'today', 'tomorrow', or 'this <weekday>' (America/Los_Angeles).
    """
    if "://" in course:
        return {"error": "Pass a course name or alias, not a URL."}

    try:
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
            "windows": [],
            "error": f"No forecast hours available for {target_date}.",
        }

    ranked = rank_rounds(day_hours)
    result = {
        "course": resolved["name"],
        "location": resolved.get("location", ""),
        "date": target_date,
        "status": ranked["status"],
        "windows": ranked["windows"][:5],
        "fallback": ranked["fallback"],
    }
    if _DEBUG:
        print(f"[DEBUG tool input] course={course!r} date={date!r}", file=sys.stderr)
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
        tools=[get_golf_weather],
        system_prompt=system_prompt,
        callback_handler=None,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Golf weather assistant (Strands + Ollama).")
    parser.add_argument("prompt", nargs="?", help="Question for the golf weather agent.")
    parser.add_argument("--model", help=f"Ollama model ID (default: {DEFAULT_OLLAMA_MODEL}).")
    parser.add_argument("--host", help=f"Ollama host URL (default: {DEFAULT_OLLAMA_HOST}).")
    parser.add_argument("--debug", action="store_true", help="Print get_golf_weather input/output to stderr.")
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
