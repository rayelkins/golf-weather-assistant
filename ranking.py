"""Pure Python playability scoring and ranking for golf forecast windows.

No network access, filesystem I/O, or LLM/Ollama dependencies.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import math
from typing import Any, Mapping
from zoneinfo import ZoneInfo

SAN_DIEGO_TZ = "America/Los_Angeles"

DEFAULT_PREFERENCES: dict[str, Any] = {
    "ideal_temp_f": 70.0,
    "min_temp_f": 45.0,
    "max_temp_f": 100.0,
    "max_comfort_wind_mph": 5.0,
    "start_hour": 7,
    "end_hour": 18,
    "min_score": 0.0,
}

DEFAULT_ROUND_PREFERENCES: dict[str, Any] = {
    "round_hours": 4,
    "timezone": SAN_DIEGO_TZ,
    "start_hour": 7,
    "end_hour": 18,
    "finish_by_minutes": None,
    "max_precip_in_per_hour": 0.0,
    "max_precip_total_in": 0.0,
    "max_precip_prob": 20.0,
    "max_wind_mph": 15.0,
    "max_gust_mph": 22.0,
    "max_cloud_cover_pct": 100.0,
}

_REQUIRED_PLAY_FIELDS = (
    "wind_mph",
    "wind_gust_mph",
    "cloud_cover_pct",
    "precip_prob",
)


def merge_preferences(preferences: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge caller preferences onto DEFAULT_PREFERENCES."""
    merged = dict(DEFAULT_PREFERENCES)
    if preferences:
        merged.update(preferences)
    return merged


def merge_round_preferences(preferences: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge caller preferences onto DEFAULT_ROUND_PREFERENCES."""
    merged = dict(DEFAULT_ROUND_PREFERENCES)
    if preferences:
        merged.update(preferences)
    return merged


def _parse_local_hour(timestamp: str, tz: ZoneInfo) -> datetime:
    """Parse an ISO-8601 timestamp into the configured local timezone."""
    dt = datetime.fromisoformat(timestamp)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def _read_number(entry: Mapping[str, Any], field: str) -> float | None:
    """Return a finite float if present and valid, otherwise None (never coerces missing to 0)."""
    if field not in entry:
        return None
    value = entry[field]
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    if not math.isfinite(result):
        return None
    return result


def evaluate_hour(
    hour: Mapping[str, Any],
    preferences: Mapping[str, Any] | None = None,
) -> tuple[float, list[str]]:
    """Return a (0-100 playability score, reasons) tuple for one hourly entry."""
    prefs = merge_preferences(preferences)
    temp = float(hour["temperature_f"])
    wind = float(hour["wind_mph"])
    precip_prob = float(hour["precip_prob"])
    precip_in = float(hour.get("precip_in", 0.0))

    ideal_temp = float(prefs["ideal_temp_f"])
    min_temp = float(prefs["min_temp_f"])
    max_temp = float(prefs["max_temp_f"])
    comfort_wind = float(prefs["max_comfort_wind_mph"])

    reasons: list[str] = []

    # Temperature comfort peaks at ideal_temp_f.
    temp_diff = temp - ideal_temp
    temp_penalty = abs(temp_diff) * 1.5
    if temp < min_temp:
        temp_penalty += 20.0
        reasons.append(f"too cold ({temp:.0f}F)")
    elif temp > max_temp:
        temp_penalty += 20.0
        reasons.append(f"too hot ({temp:.0f}F)")
    elif abs(temp_diff) <= 3.0:
        reasons.append(f"ideal temp ({temp:.0f}F)")
    elif abs(temp_diff) <= 10.0:
        reasons.append(f"comfortable temp ({temp:.0f}F)")
    elif temp_diff < 0:
        reasons.append(f"cool ({temp:.0f}F)")
    else:
        reasons.append(f"warm ({temp:.0f}F)")

    # Light breeze is fine; strong wind degrades play quickly.
    wind_penalty = max(0.0, wind - comfort_wind) * 2.5
    if wind <= comfort_wind:
        reasons.append(f"calm wind ({wind:.0f} mph)")
    elif wind <= comfort_wind + 10.0:
        reasons.append(f"breezy ({wind:.0f} mph)")
    else:
        reasons.append(f"strong wind ({wind:.0f} mph)")

    # Rain probability and measurable precipitation.
    rain_penalty = precip_prob * 0.6 + precip_in * 100.0
    if precip_prob == 0 and precip_in == 0:
        reasons.append("dry (0% rain)")
    elif precip_prob <= 20 and precip_in == 0:
        reasons.append(f"low rain chance ({precip_prob:.0f}%)")
    else:
        reasons.append(f"rain risk ({precip_prob:.0f}%)")
    if precip_in > 0:
        reasons.append(f"measurable rain ({precip_in:.2f} in)")

    score = 100.0 - temp_penalty - wind_penalty - rain_penalty
    return round(max(0.0, min(100.0, score)), 2), reasons


def score_hour(
    hour: Mapping[str, Any],
    preferences: Mapping[str, Any] | None = None,
) -> float:
    """Return a 0-100 playability score for a single hourly forecast."""
    score, _ = evaluate_hour(hour, preferences=preferences)
    return score


def is_daylight_hour(timestamp: str, start_hour: int = 7, end_hour: int = 18) -> bool:
    """Return True if an ISO-8601 timestamp falls within tee-time hours."""
    dt = datetime.fromisoformat(timestamp)
    return start_hour <= dt.hour <= end_hour


def rank_hourly(
    hourly_data: list[Mapping[str, Any]],
    preferences: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Score and rank a single list of hourly forecast dicts with reasons."""
    prefs = merge_preferences(preferences)
    start_hour = int(prefs["start_hour"])
    end_hour = int(prefs["end_hour"])
    min_score = float(prefs["min_score"])

    ranked: list[dict[str, Any]] = []
    for hour in hourly_data:
        if not is_daylight_hour(hour["time"], start_hour=start_hour, end_hour=end_hour):
            continue
        score, reasons = evaluate_hour(hour, preferences=prefs)
        if score < min_score:
            continue
        ranked.append(
            {
                "time": hour["time"],
                "score": score,
                "temperature_f": float(hour["temperature_f"]),
                "wind_mph": float(hour["wind_mph"]),
                "precip_prob": float(hour["precip_prob"]),
                "precip_in": float(hour.get("precip_in", 0.0)),
                "reasons": reasons,
            }
        )
    ranked.sort(key=lambda item: (-item["score"], item["time"]))
    return ranked


def rank_windows(
    courses: list[dict[str, Any]],
    forecasts: dict[str, list[dict[str, Any]]],
    preferences: Mapping[str, Any] | None = None,
    *,
    start_hour: int | None = None,
    end_hour: int | None = None,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    """Score and rank tee-time hours across courses with playability reasons."""
    prefs = merge_preferences(preferences)
    if start_hour is not None:
        prefs["start_hour"] = start_hour
    if end_hour is not None:
        prefs["end_hour"] = end_hour
    if min_score is not None:
        prefs["min_score"] = min_score

    ranked: list[dict[str, Any]] = []
    for course in courses:
        course_id = course["id"]
        for item in rank_hourly(forecasts.get(course_id, []), preferences=prefs):
            ranked.append(
                {
                    "course_id": course_id,
                    "course_name": course["name"],
                    "location": course.get("location", ""),
                    **item,
                }
            )
    ranked.sort(key=lambda item: (-item["score"], item["time"], item["course_name"]))
    return ranked


def window_rank_key(window: Mapping[str, Any]) -> tuple[float, float, float, float, float, datetime]:
    """Return the canonical ranking sort key for a complete round window.

    Priority order (strict, lower is better):
      1. total_precip_in
      2. max_precip_prob
      3. max_gust_mph
      4. avg_wind_mph
      5. avg_cloud_cover_pct
      6. earliest start_time
    """
    metrics = window["metrics"]
    start_dt = datetime.fromisoformat(window["start_time"])
    return (
        float(metrics["total_precip_in"]),
        float(metrics["max_precip_prob"]),
        float(metrics["max_gust_mph"]),
        float(metrics["avg_wind_mph"]),
        float(metrics["avg_cloud_cover_pct"]),
        start_dt,
    )


def compare_course_rounds(entries: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Order per-course `rank_rounds` results deterministically.

    Each item in `entries` must contain:
      - `course`: canonical course name
      - `location`: location string (optional)
      - `ranked`: dict returned by `rank_rounds()`

    Qualifying windows always beat unqualified fallbacks. Exact ties on the full
    `window_rank_key` tuple are reported explicitly with `winner=None` and
    alphabetically sorted `tied_courses` so input order never changes results.
    """
    qualifying: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    fallbacks: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    schedule_conflicts: list[dict[str, Any]] = []
    insufficient: list[dict[str, Any]] = []

    for entry in entries:
        course_name = str(entry["course"])
        location = str(entry.get("location", ""))
        ranked = entry["ranked"]
        status = ranked["status"]

        if status == "ok" and ranked.get("windows"):
            best = ranked["windows"][0]
            key = window_rank_key(best)
            item: dict[str, Any] = {
                "course": course_name,
                "location": location,
                "status": "ok",
                "qualified": True,
                "label": "qualifying_window",
                "best_window": best,
                "reasons": list(best.get("reasons", [])),
            }
            if "course_id" in entry and entry["course_id"]:
                item["course_id"] = str(entry["course_id"])
            qualifying.append((key, item))
        elif status == "fallback" and ranked.get("fallback") and ranked["fallback"].get("window"):
            fb = ranked["fallback"]
            best = fb["window"]
            key = window_rank_key(best)
            item = {
                "course": course_name,
                "location": location,
                "status": "fallback",
                "qualified": False,
                "label": fb.get("label", "no_qualifying_window"),
                "best_window": best,
                "reasons": list(best.get("reasons", [])),
                "explanation": fb.get("explanation", ""),
            }
            if "course_id" in entry and entry["course_id"]:
                item["course_id"] = str(entry["course_id"])
            fallbacks.append((key, item))
        elif status == "schedule_conflict":
            fb = ranked.get("fallback") or {}
            schedule_conflicts.append(
                {
                    "course": course_name,
                    "location": location,
                    "reason": fb.get(
                        "explanation",
                        "Schedule conflict: no hourly tee-off window fits the requested duration and finish-by cutoff.",
                    ),
                }
            )
        else:
            fb = ranked.get("fallback") or {}
            insufficient.append(
                {
                    "course": course_name,
                    "location": location,
                    "reason": fb.get("explanation", "Insufficient data: no complete forecast window."),
                }
            )

    qualifying.sort(key=lambda item: (item[0], item[1]["course"].lower()))
    fallbacks.sort(key=lambda item: (item[0], item[1]["course"].lower()))
    ranked_courses = [item[1] for item in qualifying] + [item[1] for item in fallbacks]

    if qualifying:
        best_key = qualifying[0][0]
        tied = sorted(item[1]["course"] for item in qualifying if item[0] == best_key)
        if len(tied) > 1:
            return {
                "status": "tie",
                "winner": None,
                "tied_courses": tied,
                "ranked_courses": ranked_courses,
                "schedule_conflicts": schedule_conflicts,
                "insufficient_data": insufficient,
            }
        return {
            "status": "ok",
            "winner": tied[0],
            "tied_courses": [],
            "ranked_courses": ranked_courses,
            "schedule_conflicts": schedule_conflicts,
            "insufficient_data": insufficient,
        }

    if fallbacks:
        return {
            "status": "fallback",
            "winner": None,
            "tied_courses": [],
            "ranked_courses": ranked_courses,
            "schedule_conflicts": schedule_conflicts,
            "insufficient_data": insufficient,
        }

    if schedule_conflicts:
        return {
            "status": "schedule_conflict",
            "winner": None,
            "tied_courses": [],
            "ranked_courses": [],
            "schedule_conflicts": schedule_conflicts,
            "insufficient_data": insufficient,
        }

    return {
        "status": "no_usable_data",
        "winner": None,
        "tied_courses": [],
        "ranked_courses": [],
        "schedule_conflicts": schedule_conflicts,
        "insufficient_data": insufficient,
    }


def _index_hourly_by_local_hour(
    hourly_data: list[Mapping[str, Any]],
    tz: ZoneInfo,
) -> dict[datetime, Mapping[str, Any]]:
    """Index valid hourly forecast entries by exact local hour."""
    by_hour: dict[datetime, Mapping[str, Any]] = {}
    for entry in hourly_data:
        raw_time = entry.get("time")
        if not isinstance(raw_time, str):
            continue
        try:
            dt = _parse_local_hour(raw_time, tz).replace(minute=0, second=0, microsecond=0)
        except ValueError:
            continue
        by_hour[dt] = entry
    return by_hour


def _evaluate_indexed_window(
    by_hour: Mapping[datetime, Mapping[str, Any]],
    start_dt: datetime,
    prefs: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate a single round window starting at start_dt against prefs.

    Precipitation alignment:
      Hourly precipitation (`precip_in`) at timestamp T represents accumulation
      over the preceding hour (T-1h, T]. A round starting at t0 covering
      [t0, t0+round_hours) therefore aligns precipitation with
      t0+1h .. t0+round_hours.

    Missing data:
      Any missing forecast hour (including the trailing precipitation hour) or
      missing/null/non-finite required value marks the window incomplete and
      unqualified.
    """
    round_hours = int(prefs["round_hours"])
    max_precip_hr = float(prefs["max_precip_in_per_hour"])
    max_precip_total = float(prefs["max_precip_total_in"])
    max_precip_prob = float(prefs["max_precip_prob"])
    max_wind = float(prefs["max_wind_mph"])
    max_gust = float(prefs["max_gust_mph"])
    max_cloud = float(prefs["max_cloud_cover_pct"])

    end_dt = start_dt + timedelta(hours=round_hours)
    play_dts = [start_dt + timedelta(hours=offset) for offset in range(round_hours)]
    precip_dts = [start_dt + timedelta(hours=offset) for offset in range(1, round_hours + 1)]

    missing_reasons: list[str] = []
    temps: list[float] = []
    winds: list[float] = []
    gusts: list[float] = []
    clouds: list[float] = []
    precip_probs: list[float] = []
    precips: list[float] = []

    for dt in play_dts:
        entry = by_hour.get(dt)
        label = dt.strftime("%Y-%m-%dT%H:%M")
        if entry is None:
            missing_reasons.append(f"missing forecast hour {label}")
            continue
        temp_val = _read_number(entry, "temperature_f")
        if temp_val is not None:
            temps.append(temp_val)
        for field in _REQUIRED_PLAY_FIELDS:
            val = _read_number(entry, field)
            if val is None:
                missing_reasons.append(f"missing {field} at {label}")
            elif field == "wind_mph":
                winds.append(val)
            elif field == "wind_gust_mph":
                gusts.append(val)
            elif field == "cloud_cover_pct":
                clouds.append(val)
            elif field == "precip_prob":
                precip_probs.append(val)

    for dt in precip_dts:
        entry = by_hour.get(dt)
        label = dt.strftime("%Y-%m-%dT%H:%M")
        if entry is None:
            missing_reasons.append(f"missing precipitation hour {label}")
            continue
        val = _read_number(entry, "precip_in")
        if val is None:
            missing_reasons.append(f"missing precip_in at {label}")
        else:
            precips.append(val)

    start_iso = start_dt.isoformat()
    end_iso = end_dt.isoformat()

    if missing_reasons:
        return {
            "start_time": start_iso,
            "end_time": end_iso,
            "qualified": False,
            "complete": False,
            "metrics": None,
            "reasons": missing_reasons,
        }

    total_precip = round(sum(precips), 4)
    max_precip_in = max(precips)
    peak_precip_prob = max(precip_probs)
    avg_wind = round(sum(winds) / len(winds), 2)
    peak_gust = max(gusts)
    avg_cloud = round(sum(clouds) / len(clouds), 2)

    metrics = {
        "total_precip_in": total_precip,
        "max_precip_in_per_hour": max_precip_in,
        "max_precip_prob": peak_precip_prob,
        "avg_wind_mph": avg_wind,
        "max_gust_mph": peak_gust,
        "avg_cloud_cover_pct": avg_cloud,
    }
    if len(temps) == round_hours:
        metrics["avg_temp_f"] = round(sum(temps) / len(temps), 1)
        metrics["min_temp_f"] = round(min(temps), 1)
        metrics["max_temp_f"] = round(max(temps), 1)

    disq_reasons: list[str] = []
    for dt, amount in zip(precip_dts, precips):
        if amount > max_precip_hr:
            amount_str = f"{amount:.2f} in" if amount >= 0.005 else "<0.01 in"
            disq_reasons.append(
                f"rain forecast during round ({amount_str} ending {dt.strftime('%H:%M')})"
            )
    if total_precip > max_precip_total and not disq_reasons:
        disq_reasons.append(f"total rain exceeds max ({total_precip:.2f} in > {max_precip_total:.2f} in)")
    if peak_precip_prob > max_precip_prob:
        disq_reasons.append(f"rain probability exceeds max ({peak_precip_prob:.0f}% > {max_precip_prob:.0f}%)")
    if avg_wind > max_wind:
        disq_reasons.append(f"wind exceeds max ({avg_wind:.1f} mph > {max_wind:.1f} mph)")
    if peak_gust > max_gust:
        disq_reasons.append(f"gusts exceed max ({peak_gust:.0f} mph > {max_gust:.0f} mph)")
    if avg_cloud > max_cloud:
        disq_reasons.append(f"cloud cover exceeds max ({avg_cloud:.0f}% > {max_cloud:.0f}%)")

    if disq_reasons:
        return {
            "start_time": start_iso,
            "end_time": end_iso,
            "qualified": False,
            "complete": True,
            "metrics": metrics,
            "reasons": disq_reasons,
        }

    reasons = [
        f"dry ({total_precip:.2f} in, max {peak_precip_prob:.0f}% prob)",
        f"manageable wind (avg {avg_wind:.1f} mph, gusts {peak_gust:.0f} mph)",
        f"cloud cover ({avg_cloud:.0f}% avg)",
    ]
    return {
        "start_time": start_iso,
        "end_time": end_iso,
        "qualified": True,
        "complete": True,
        "metrics": metrics,
        "reasons": reasons,
    }


def evaluate_round_window(
    hourly_data: list[Mapping[str, Any]],
    start_time: str,
    preferences: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one exact round window without ranking or substituting alternatives."""
    prefs = merge_round_preferences(preferences)
    round_hours = int(prefs["round_hours"])
    if round_hours < 1:
        raise ValueError(f"round_hours must be at least 1, got {round_hours!r}.")
    tz = ZoneInfo(str(prefs["timezone"]))
    start_dt = _parse_local_hour(start_time, tz)
    if start_dt.minute != 0 or start_dt.second != 0 or start_dt.microsecond != 0:
        raise ValueError(f"start_time must be aligned to an exact hour, got {start_time!r}.")
    by_hour = _index_hourly_by_local_hour(hourly_data, tz)
    return _evaluate_indexed_window(by_hour, start_dt, prefs)


def rank_rounds(
    hourly_data: list[Mapping[str, Any]],
    preferences: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Rank consecutive multi-hour golf rounds in San Diego local time.

    Priority order (strict):
      1. Dry conditions (total precipitation, then peak precipitation probability)
      2. Manageable wind (peak wind gust, then average sustained wind)
      3. Clearer skies (average cloud cover percentage)
      4. Earliest start time as deterministic tie-breaker

    Precipitation alignment:
      Hourly precipitation (`precip_in`) at timestamp T represents accumulation
      over the preceding hour (T-1h, T]. A round starting at t0 covering
      [t0, t0+round_hours) therefore aligns precipitation with
      t0+1h .. t0+round_hours.

    Missing data:
      Any missing forecast hour (including the trailing precipitation hour) or
      missing/null/non-finite required value disqualifies the window and is
      never treated as good weather.
    """
    prefs = merge_round_preferences(preferences)
    round_hours = int(prefs["round_hours"])
    if round_hours < 1:
        raise ValueError(f"round_hours must be at least 1, got {round_hours!r}.")
    tz = ZoneInfo(str(prefs["timezone"]))
    start_bound = int(prefs["start_hour"])
    end_bound = int(prefs["end_hour"])
    raw_finish_by_minutes = prefs.get("finish_by_minutes")
    cutoff_minutes = end_bound * 60 if raw_finish_by_minutes is None else int(raw_finish_by_minutes)
    cutoff_label = f"{cutoff_minutes // 60:02d}:{cutoff_minutes % 60:02d}"

    by_hour = _index_hourly_by_local_hour(hourly_data, tz)

    qualifying: list[dict[str, Any]] = []
    disqualified: list[dict[str, Any]] = []
    complete_disqualified: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    for start_dt in sorted(by_hour):
        end_dt = start_dt + timedelta(hours=round_hours)
        # Enforce local tee-time bounds (round must start >= start_bound and finish <= cutoff_minutes).
        if start_dt.hour < start_bound:
            continue
        if end_dt.date() != start_dt.date() or end_dt.hour * 60 + end_dt.minute > cutoff_minutes:
            continue

        window = _evaluate_indexed_window(by_hour, start_dt, prefs)
        if not window["complete"]:
            disqualified.append(window)
            continue

        rank_key = window_rank_key(window)
        if window["qualified"]:
            window["_rank_key"] = rank_key
            qualifying.append(window)
        else:
            disqualified.append(window)
            complete_disqualified.append((rank_key, window))

    if qualifying:
        qualifying.sort(key=lambda w: w["_rank_key"])
        for w in qualifying:
            w.pop("_rank_key", None)
        return {
            "status": "ok",
            "windows": qualifying,
            "disqualified": disqualified,
            "fallback": None,
        }

    # No qualifying window: distinguish schedule conflicts, missing data, and preference misses.
    if not complete_disqualified:
        if not disqualified:
            schedule_impossible = start_bound * 60 + round_hours * 60 > cutoff_minutes
            if by_hour or schedule_impossible:
                explanation = (
                    f"Schedule conflict: no hourly tee-off window fits an estimated "
                    f"{round_hours}-hour round finishing by {cutoff_label}."
                )
                return {
                    "status": "schedule_conflict",
                    "windows": [],
                    "disqualified": disqualified,
                    "fallback": {
                        "label": "schedule_conflict",
                        "window": None,
                        "explanation": explanation,
                    },
                }
            explanation = (
                f"Insufficient data: no complete {round_hours}-hour forecast windows "
                "fell within tee-time hours."
            )
        else:
            missing_summary: list[str] = []
            for item in disqualified:
                for reason in item["reasons"]:
                    if reason not in missing_summary:
                        missing_summary.append(reason)
            explanation = "Insufficient data: " + "; ".join(missing_summary[:5])
        return {
            "status": "insufficient_data",
            "windows": [],
            "disqualified": disqualified,
            "fallback": {
                "label": "insufficient_data",
                "window": None,
                "explanation": explanation,
            },
        }

    complete_disqualified.sort(key=lambda item: item[0])
    best_fallback = complete_disqualified[0][1]
    summary_reasons: list[str] = []
    for _, item in complete_disqualified:
        for reason in item["reasons"]:
            if reason not in summary_reasons:
                summary_reasons.append(reason)
    explanation = f"No {round_hours}-hour window qualified: " + "; ".join(summary_reasons[:5])

    return {
        "status": "fallback",
        "windows": [],
        "disqualified": disqualified,
        "fallback": {
            "label": "no_qualifying_window",
            "window": best_fallback,
            "explanation": explanation,
        },
    }
