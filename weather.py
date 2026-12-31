"""Weather data loading for golf-weather-assistant."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import HTTPRedirectHandler, build_opener

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_HOST = "api.open-meteo.com"
DEFAULT_TIMEZONE = "America/Los_Angeles"
REQUIRED_HOURLY_FIELDS = (
    "time",
    "temperature_2m",
    "wind_speed_10m",
    "precipitation_probability",
    "precipitation",
)
OPTIONAL_HOURLY_FIELDS = (
    "wind_gusts_10m",
    "cloud_cover",
)
REQUESTED_HOURLY_FIELDS = REQUIRED_HOURLY_FIELDS[1:] + OPTIONAL_HOURLY_FIELDS
VALID_WIND_UNITS = {"mph", "mp/h"}
VALID_PRECIP_UNITS = {"inch", "in"}


class WeatherError(RuntimeError):
    """Raised when loading, fetching, or validating weather data fails."""


class _NoRedirectHandler(HTTPRedirectHandler):
    """Reject all HTTP redirects so responses cannot steer requests to another host."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise WeatherError(f"Refusing HTTP redirect ({code}) to {newurl}")


_OPENER = build_opener(_NoRedirectHandler)


def validate_booking_url(raw_url: Any) -> str | None:
    """Return raw_url if it is an absolute HTTPS URL with a host and no credentials.

    Format validation is not proof of ownership; provenance comes from manual
    verification before adding a URL to courses.json.
    """
    if not isinstance(raw_url, str) or not raw_url:
        return None
    if raw_url != raw_url.strip() or any(ch.isspace() or ord(ch) < 32 for ch in raw_url):
        return None
    parsed = urlparse(raw_url)
    if parsed.scheme != "https" or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return None
    return raw_url


def load_courses(path: str | Path = "courses.json") -> list[dict[str, Any]]:
    """Load golf course metadata from a JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("courses.json must contain a list of course objects")
    return data


def resolve_course(query: str, courses: list[dict[str, Any]]) -> dict[str, Any]:
    """Resolve a course by ID, name, or alias (case-insensitive)."""
    needle = query.strip().lower()
    for course in courses:
        candidates = [course["id"], course["name"], *course.get("aliases", [])]
        if any(needle == c.strip().lower() for c in candidates):
            return course
    raise KeyError(f"Unknown course or alias: {query!r}")


def build_forecast_url(
    course: dict[str, Any],
    days: int = 3,
    timezone: str = DEFAULT_TIMEZONE,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """Build an Open-Meteo hourly forecast URL requesting wind in mph."""
    if course.get("latitude") is None or course.get("longitude") is None:
        label = course.get("id") or course.get("name") or "unknown"
        raise WeatherError(f"Course '{label}' is missing verified 'latitude' or 'longitude'")
    query: dict[str, Any] = {
        "latitude": course["latitude"],
        "longitude": course["longitude"],
        "hourly": ",".join(REQUESTED_HOURLY_FIELDS),
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "timezone": timezone,
    }
    if start_date and end_date:
        query["start_date"] = start_date
        query["end_date"] = end_date
    else:
        query["forecast_days"] = max(1, min(days, 16))
    return f"{OPEN_METEO_URL}?{urlencode(query)}"


def _coerce_float(value: Any, field: str, index: int) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WeatherError(f"Invalid numeric value for '{field}' at index {index}: {value!r}")
    return float(value)


def validate_open_meteo_payload(payload: Any) -> dict[str, Any]:
    """Validate structure and units of an Open-Meteo forecast JSON payload."""
    if not isinstance(payload, dict):
        raise WeatherError("Open-Meteo response must be a JSON object")
    if payload.get("error") is True:
        reason = payload.get("reason", "unknown API error")
        raise WeatherError(f"Open-Meteo API error: {reason}")

    units = payload.get("hourly_units")
    if isinstance(units, dict):
        if "wind_speed_10m" in units:
            wind_unit = str(units["wind_speed_10m"]).lower()
            if wind_unit not in VALID_WIND_UNITS:
                raise WeatherError(
                    f"Expected wind_speed_10m unit in mph, got {units['wind_speed_10m']!r}"
                )
        if "precipitation" in units:
            precip_unit = str(units["precipitation"]).lower()
            if precip_unit not in VALID_PRECIP_UNITS:
                raise WeatherError(
                    f"Expected precipitation unit in inch, got {units['precipitation']!r}"
                )

    tz = payload.get("timezone")
    if tz is not None and tz != DEFAULT_TIMEZONE:
        raise WeatherError(f"Expected timezone {DEFAULT_TIMEZONE!r}, got {tz!r}")

    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        raise WeatherError("Open-Meteo response is missing 'hourly' object")

    for field in REQUIRED_HOURLY_FIELDS:
        if field not in hourly or not isinstance(hourly[field], list):
            raise WeatherError(f"Open-Meteo response is missing hourly list '{field}'")

    times = hourly["time"]
    if not times:
        raise WeatherError("Open-Meteo response contains no hourly timestamps")

    expected_len = len(times)
    for field in REQUIRED_HOURLY_FIELDS[1:]:
        if len(hourly[field]) != expected_len:
            raise WeatherError(
                f"Hourly field '{field}' length ({len(hourly[field])}) does not match 'time' ({expected_len})"
            )
    for field in OPTIONAL_HOURLY_FIELDS:
        if field in hourly:
            if not isinstance(hourly[field], list):
                raise WeatherError(f"Open-Meteo hourly field '{field}' must be a list")
            if len(hourly[field]) != expected_len:
                raise WeatherError(
                    f"Hourly field '{field}' length ({len(hourly[field])}) does not match 'time' ({expected_len})"
                )

    for idx, timestamp in enumerate(times):
        if not isinstance(timestamp, str):
            raise WeatherError(f"Invalid timestamp at index {idx}: {timestamp!r}")
        try:
            datetime.fromisoformat(timestamp)
        except ValueError as exc:
            raise WeatherError(f"Malformed ISO-8601 timestamp at index {idx}: {timestamp!r}") from exc

    return hourly


def _coerce_optional_float(value: Any, field: str, index: int) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WeatherError(f"Invalid numeric value for '{field}' at index {index}: {value!r}")
    return float(value)


def normalize_open_meteo_hourly(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate and convert an Open-Meteo hourly response into a list of hour dicts."""
    hourly = validate_open_meteo_payload(payload)
    times = hourly["time"]
    temps = hourly["temperature_2m"]
    winds = hourly["wind_speed_10m"]
    gusts = hourly.get("wind_gusts_10m")
    clouds = hourly.get("cloud_cover")
    precip_probs = hourly["precipitation_probability"]
    precips = hourly["precipitation"]

    records: list[dict[str, Any]] = []
    for idx, timestamp in enumerate(times):
        records.append(
            {
                "time": timestamp,
                "temperature_f": _coerce_float(temps[idx], "temperature_2m", idx),
                "wind_mph": _coerce_optional_float(winds[idx], "wind_speed_10m", idx),
                "wind_gust_mph": _coerce_optional_float(gusts[idx], "wind_gusts_10m", idx) if gusts is not None else None,
                "cloud_cover_pct": _coerce_optional_float(clouds[idx], "cloud_cover", idx) if clouds is not None else None,
                "precip_prob": _coerce_optional_float(precip_probs[idx], "precipitation_probability", idx),
                "precip_in": _coerce_optional_float(precips[idx], "precipitation", idx),
            }
        )
    return records


def fetch_forecast(
    course: dict[str, Any],
    days: int = 3,
    timeout: float = 10.0,
    timezone: str = DEFAULT_TIMEZONE,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch, validate, and normalize hourly forecast data from Open-Meteo.

    Uses the hard-coded HTTPS Open-Meteo endpoint and rejects all HTTP redirects.
    """
    label = course.get("id") or course.get("name") or "unknown"
    url = build_forecast_url(
        course,
        days=days,
        timezone=timezone,
        start_date=start_date,
        end_date=end_date,
    )
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != OPEN_METEO_HOST:
        raise WeatherError(f"Blocked unexpected forecast URL: {url}")

    try:
        with _OPENER.open(url, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except WeatherError:
        raise
    except HTTPError as exc:
        raise WeatherError(f"Open-Meteo HTTP {exc.code} for course '{label}': {exc.reason}") from exc
    except URLError as exc:
        raise WeatherError(f"Open-Meteo request failed for course '{label}': {exc.reason}") from exc
    except (TimeoutError, OSError, UnicodeDecodeError) as exc:
        raise WeatherError(f"Failed reading Open-Meteo response for course '{label}': {exc}") from exc

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise WeatherError(f"Invalid JSON from Open-Meteo for course '{label}': {exc}") from exc

    return normalize_open_meteo_hourly(payload)


def load_fixture_forecasts(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load forecasts keyed by course ID from a local JSON fixture."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        raise WeatherError("Fixture file must contain a JSON object keyed by course ID")

    forecasts: dict[str, list[dict[str, Any]]] = {}
    for course_id, payload in raw.items():
        if isinstance(payload, dict) and "hourly" in payload:
            forecasts[course_id] = normalize_open_meteo_hourly(payload)
        elif isinstance(payload, list):
            forecasts[course_id] = payload
        else:
            raise WeatherError(f"Unsupported forecast format for course '{course_id}'")
    return forecasts
