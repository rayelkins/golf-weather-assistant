"""Unit tests for ranking logic and fixture loading."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

from datetime import datetime
from zoneinfo import ZoneInfo

import agent as agent_mod
from agent import (
    _build_system_prompt,
    _validate_local_ollama_host,
    compare_golf_weather,
    format_booking_links,
    format_favorites_comparison,
    format_single_course_fallback,
    get_golf_weather,
    main as agent_main,
    parse_finish_by,
    resolve_target_date,
)
from ranking import evaluate_hour, rank_hourly, rank_rounds, rank_windows, score_hour
from weather import (
    DEFAULT_TIMEZONE,
    OPEN_METEO_HOST,
    WeatherError,
    _NoRedirectHandler,
    build_forecast_url,
    fetch_forecast,
    load_courses,
    load_fixture_forecasts,
    normalize_open_meteo_hourly,
    resolve_course,
    validate_booking_url,
)

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "forecast_sample.json"
COURSES_PATH = ROOT / "courses.json"


class RankingTests(unittest.TestCase):
    def test_ideal_hour_scores_100(self) -> None:
        ideal = {
            "time": "2026-12-30T11:00",
            "temperature_f": 70,
            "wind_mph": 4,
            "precip_prob": 0,
            "precip_in": 0.0,
        }
        self.assertEqual(score_hour(ideal), 100.0)

    def test_stormy_hour_scores_low(self) -> None:
        stormy = {
            "time": "2026-12-30T12:00",
            "temperature_f": 42,
            "wind_mph": 30,
            "precip_prob": 95,
            "precip_in": 0.3,
        }
        self.assertEqual(score_hour(stormy), 0.0)

    def test_rank_windows_orders_best_first_and_filters_night(self) -> None:
        courses = load_courses(COURSES_PATH)
        forecasts = load_fixture_forecasts(FIXTURE_PATH)

        ranked = rank_windows(courses, forecasts)

        # 06:00 at Pebble Beach should be excluded by default daylight window (07:00-18:00).
        self.assertTrue(all(item["time"] != "2026-12-30T06:00" for item in ranked))
        self.assertGreater(len(ranked), 0)
        # Scores must be strictly non-increasing.
        scores = [item["score"] for item in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))
        # Bandon Dunes stormy windows should fall behind Torrey Pines & TPC Scottsdale.
        self.assertNotEqual(ranked[0]["course_id"], "bandon-dunes")
        self.assertEqual(ranked[-1]["course_id"], "bandon-dunes")

    def test_min_score_filters_poor_windows(self) -> None:
        courses = load_courses(COURSES_PATH)
        forecasts = load_fixture_forecasts(FIXTURE_PATH)

        ranked = rank_windows(courses, forecasts, min_score=50.0)
        self.assertTrue(all(item["score"] >= 50.0 for item in ranked))
        self.assertTrue(all(item["course_id"] != "bandon-dunes" for item in ranked))

    def test_course_aliases_and_verified_coordinates(self) -> None:
        courses = load_courses(COURSES_PATH)
        for course in courses:
            self.assertIsInstance(course.get("verified"), bool)
            self.assertIsInstance(course.get("aliases"), list)
            self.assertGreater(len(course["aliases"]), 0)
            if course["verified"]:
                self.assertTrue(-90.0 <= float(course["latitude"]) <= 90.0)
                self.assertTrue(-180.0 <= float(course["longitude"]) <= 180.0)
            elif course.get("latitude") is not None or course.get("longitude") is not None:
                self.assertTrue(-90.0 <= float(course["latitude"]) <= 90.0)
                self.assertTrue(-180.0 <= float(course["longitude"]) <= 180.0)

        self.assertEqual(resolve_course("Pebble", courses)["id"], "pebble-beach")
        self.assertEqual(resolve_course("torrey south", courses)["id"], "torrey-pines-south")
        self.assertEqual(resolve_course("Stadium Course", courses)["id"], "tpc-scottsdale")
        self.assertEqual(resolve_course("bandon-dunes", courses)["id"], "bandon-dunes")
        with self.assertRaises(KeyError):
            resolve_course("unknown-course", courses)

        with self.assertRaises(WeatherError):
            build_forecast_url({"id": "missing-coords", "latitude": None, "longitude": None})

    def test_build_forecast_url_uses_la_timezone_and_mph(self) -> None:
        course = load_courses(COURSES_PATH)[0]
        url = build_forecast_url(course, days=3)
        parsed = urlparse(url)
        qs = parse_qs(parsed.query)
        self.assertEqual(parsed.scheme, "https")
        self.assertEqual(parsed.hostname, OPEN_METEO_HOST)
        self.assertEqual(qs["timezone"], [DEFAULT_TIMEZONE])
        self.assertEqual(qs["timezone"], ["America/Los_Angeles"])
        self.assertEqual(qs["wind_speed_unit"], ["mph"])
        self.assertEqual(qs["temperature_unit"], ["fahrenheit"])
        self.assertEqual(qs["precipitation_unit"], ["inch"])
        hourly_fields = qs["hourly"][0].split(",")
        self.assertIn("wind_gusts_10m", hourly_fields)
        self.assertIn("cloud_cover", hourly_fields)

        dated_url = build_forecast_url(course, start_date="2026-12-30", end_date="2026-12-30")
        dated_qs = parse_qs(urlparse(dated_url).query)
        self.assertEqual(dated_qs["start_date"], ["2026-12-30"])
        self.assertEqual(dated_qs["end_date"], ["2026-12-30"])
        self.assertNotIn("forecast_days", dated_qs)

    def test_weather_validation_errors(self) -> None:
        # API error payload
        with self.assertRaises(WeatherError):
            normalize_open_meteo_hourly({"error": True, "reason": "bad latitude"})

        # Missing hourly object
        with self.assertRaises(WeatherError):
            normalize_open_meteo_hourly({})

        # Wrong wind unit
        with self.assertRaises(WeatherError):
            normalize_open_meteo_hourly(
                {
                    "hourly_units": {"wind_speed_10m": "km/h"},
                    "hourly": {
                        "time": ["2026-12-30T09:00"],
                        "temperature_2m": [65],
                        "wind_speed_10m": [10],
                        "precipitation_probability": [0],
                        "precipitation": [0.0],
                    },
                }
            )

        # Wrong precipitation unit
        with self.assertRaises(WeatherError):
            normalize_open_meteo_hourly(
                {
                    "hourly_units": {"precipitation": "mm"},
                    "hourly": {
                        "time": ["2026-12-30T09:00"],
                        "temperature_2m": [65],
                        "wind_speed_10m": [10],
                        "precipitation_probability": [0],
                        "precipitation": [0.0],
                    },
                }
            )

        # Wrong timezone
        with self.assertRaises(WeatherError):
            normalize_open_meteo_hourly(
                {
                    "timezone": "UTC",
                    "hourly": {
                        "time": ["2026-12-30T09:00"],
                        "temperature_2m": [65],
                        "wind_speed_10m": [10],
                        "precipitation_probability": [0],
                        "precipitation": [0.0],
                    },
                }
            )

        # Mismatched array lengths
        with self.assertRaises(WeatherError):
            normalize_open_meteo_hourly(
                {
                    "hourly": {
                        "time": ["2026-12-30T09:00", "2026-12-30T10:00"],
                        "temperature_2m": [65],
                        "wind_speed_10m": [5, 6],
                        "precipitation_probability": [0, 0],
                        "precipitation": [0.0, 0.0],
                    }
                }
            )

    def test_fetch_forecast_handles_network_and_json_errors(self) -> None:
        course = load_courses(COURSES_PATH)[0]

        with patch("weather._OPENER.open", side_effect=URLError("offline")):
            with self.assertRaises(WeatherError):
                fetch_forecast(course)

        http_err = HTTPError(
            url="https://api.open-meteo.com/v1/forecast",
            code=503,
            msg="Service Unavailable",
            hdrs=None,  # type: ignore[arg-type]
            fp=BytesIO(b""),
        )
        with patch("weather._OPENER.open", side_effect=http_err):
            with self.assertRaises(WeatherError):
                fetch_forecast(course)

        mock_resp = MagicMock()
        mock_resp.__enter__.return_value.read.return_value = b"{not-json"
        with patch("weather._OPENER.open", return_value=mock_resp):
            with self.assertRaises(WeatherError):
                fetch_forecast(course)

    def test_redirects_and_non_local_ollama_are_rejected(self) -> None:
        handler = _NoRedirectHandler()
        with self.assertRaises(WeatherError):
            handler.redirect_request(None, None, 302, "Found", {}, "https://evil.example.com/")

        self.assertEqual(_validate_local_ollama_host("http://localhost:11434"), "http://localhost:11434")
        self.assertEqual(_validate_local_ollama_host("http://127.0.0.1:11434"), "http://127.0.0.1:11434")
        with self.assertRaises(RuntimeError):
            _validate_local_ollama_host("https://remote.example.com")

    def test_rank_hourly_with_preferences_and_reasons(self) -> None:
        hourly = [
            {
                "time": "2026-12-30T08:00",
                "temperature_f": 58,
                "wind_mph": 3,
                "precip_prob": 0,
                "precip_in": 0.0,
            },
            {
                "time": "2026-12-30T13:00",
                "temperature_f": 72,
                "wind_mph": 14,
                "precip_prob": 60,
                "precip_in": 0.05,
            },
        ]
        score, reasons = evaluate_hour(hourly[0], preferences={"ideal_temp_f": 58})
        self.assertEqual(score, 100.0)
        self.assertIn("ideal temp (58F)", reasons)
        self.assertIn("calm wind (3 mph)", reasons)
        self.assertIn("dry (0% rain)", reasons)

        ranked = rank_hourly(hourly, preferences={"ideal_temp_f": 58, "min_score": 40})
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["time"], "2026-12-30T08:00")
        self.assertEqual(ranked[0]["reasons"], reasons)

        # Ensure every window from rank_windows also includes reasons.
        courses = load_courses(COURSES_PATH)
        forecasts = load_fixture_forecasts(FIXTURE_PATH)
        for item in rank_windows(courses, forecasts):
            self.assertIsInstance(item["reasons"], list)
            self.assertGreater(len(item["reasons"]), 0)

    def test_agent_tool_takes_course_and_date_not_url(self) -> None:
        # Rejects URLs.
        url_result = get_golf_weather("https://api.open-meteo.com/v1/forecast", "2026-12-30")
        self.assertIn("error", url_result)

        # Rejects bad date format.
        bad_date = get_golf_weather("pebble", "12/30/2026")
        self.assertIn("error", bad_date)

        # Resolves alias, filters by date, and returns ranked 4-hour rounds + reasons offline.
        sample_hours = load_fixture_forecasts(FIXTURE_PATH)["scenario-dry-gusts"]
        with patch("agent.fetch_forecast", return_value=sample_hours) as mock_fetch:
            result = get_golf_weather("pebble", "2026-12-30")
        mock_fetch.assert_called_once()
        _, kwargs = mock_fetch.call_args
        self.assertEqual(kwargs["start_date"], "2026-12-30")
        self.assertEqual(kwargs["end_date"], "2026-12-30")
        self.assertEqual(result["course"], "Pebble Beach Golf Links")
        self.assertEqual(result["date"], "2026-12-30")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["windows"][0]["start_time"], "2026-12-30T11:00:00-08:00")
        self.assertIn("reasons", result["windows"][0])

    def test_sunny_start_loses_when_rain_forecast_before_round_ends(self) -> None:
        scenarios = load_fixture_forecasts(FIXTURE_PATH)
        result = rank_rounds(scenarios["scenario-sunny-start-later-rain"])
        self.assertEqual(result["status"], "ok")
        # 07:00 start covers 07-11 and aligns precipitation with 08, 09, 10, 11 (0.12 in at 11:00).
        qualifying_starts = [w["start_time"] for w in result["windows"]]
        self.assertNotIn("2026-12-30T07:00:00-08:00", qualifying_starts)
        self.assertNotIn("2026-12-30T08:00:00-08:00", qualifying_starts)
        self.assertNotIn("2026-12-30T09:00:00-08:00", qualifying_starts)
        self.assertNotIn("2026-12-30T10:00:00-08:00", qualifying_starts)
        # Clearer dry afternoon window (12:00-16:00) beats 11:00-15:00 on cloud cover.
        self.assertEqual(result["windows"][0]["start_time"], "2026-12-30T12:00:00-08:00")
        sunny_disq = next(
            w for w in result["disqualified"] if w["start_time"] == "2026-12-30T07:00:00-08:00"
        )
        self.assertTrue(any("11:00" in r and "0.12 in" in r for r in sunny_disq["reasons"]))

    def test_dry_windows_rank_calmer_gusts_first(self) -> None:
        scenarios = load_fixture_forecasts(FIXTURE_PATH)
        result = rank_rounds(scenarios["scenario-dry-gusts"])
        self.assertEqual(result["status"], "ok")
        # 11:00-15:00 (gusts 10 mph, 20% cloud) beats 07:00-11:00 (gusts 20 mph, 5% cloud).
        self.assertEqual(result["windows"][0]["start_time"], "2026-12-30T11:00:00-08:00")
        self.assertEqual(result["windows"][0]["metrics"]["max_gust_mph"], 10.0)
        gustier_idx = next(
            i for i, w in enumerate(result["windows"]) if w["start_time"] == "2026-12-30T07:00:00-08:00"
        )
        self.assertGreater(gustier_idx, 0)

    def test_no_qualifying_window_returns_labeled_fallback(self) -> None:
        scenarios = load_fixture_forecasts(FIXTURE_PATH)
        result = rank_rounds(scenarios["scenario-all-bad"])
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["windows"], [])
        self.assertEqual(result["fallback"]["label"], "no_qualifying_window")
        self.assertIsNotNone(result["fallback"]["window"])
        self.assertIn("No 4-hour window qualified", result["fallback"]["explanation"])
        self.assertTrue(result["fallback"]["explanation"])

    def test_missing_forecast_hours_never_qualify(self) -> None:
        scenarios = load_fixture_forecasts(FIXTURE_PATH)
        result = rank_rounds(scenarios["scenario-missing-hours"])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["windows"], [])
        self.assertEqual(result["fallback"]["label"], "insufficient_data")
        self.assertIsNone(result["fallback"]["window"])
        self.assertIn("Insufficient data", result["fallback"]["explanation"])
        self.assertTrue(any("missing" in r for w in result["disqualified"] for r in w["reasons"]))

    def test_inline_three_proof_cases(self) -> None:
        def make_hour(
            hour: int,
            *,
            wind: float = 6.0,
            gust: float = 10.0,
            cloud: float = 10.0,
            precip_prob: float = 0.0,
            precip_in: float | None = 0.0,
        ) -> dict[str, object]:
            entry: dict[str, object] = {
                "time": f"2026-12-30T{hour:02d}:00:00-08:00",
                "wind_mph": wind,
                "wind_gust_mph": gust,
                "cloud_cover_pct": cloud,
                "precip_prob": precip_prob,
            }
            if precip_in is not None:
                entry["precip_in"] = precip_in
            return entry

        # 1. Sunny tee-off (07:00) loses to a dry window (09:00-13:00) when rain
        # arrives during 08:00-09:00 (precip_in at 09:00 aligns to (08:00, 09:00]).
        mid_round_rain = [
            make_hour(h, cloud=0.0 if h == 7 else 25.0, precip_in=0.10 if h == 9 else 0.0)
            for h in range(7, 16)
        ]
        rain_result = rank_rounds(mid_round_rain)
        self.assertEqual(rain_result["status"], "ok")
        self.assertEqual(rain_result["windows"][0]["start_time"], "2026-12-30T09:00:00-08:00")
        self.assertNotIn(
            "2026-12-30T07:00:00-08:00",
            [w["start_time"] for w in rain_result["windows"]],
        )

        # 2. Equally dry windows: lower peak gusts (11:00) beat clearer but gustier skies (07:00).
        gusts_vs_clouds = [
            make_hour(h, gust=20.0 if h < 11 else 10.0, cloud=5.0 if h < 11 else 30.0)
            for h in range(7, 16)
        ]
        gust_result = rank_rounds(gusts_vs_clouds)
        self.assertEqual(gust_result["status"], "ok")
        self.assertEqual(gust_result["windows"][0]["start_time"], "2026-12-30T11:00:00-08:00")
        self.assertEqual(gust_result["windows"][0]["metrics"]["max_gust_mph"], 10.0)

        # 3a. All complete windows miss preferences -> labeled fallback with explanation.
        all_gusty = [make_hour(h, wind=18.0, gust=30.0) for h in range(7, 13)]
        fallback_result = rank_rounds(all_gusty)
        self.assertEqual(fallback_result["status"], "fallback")
        self.assertEqual(fallback_result["fallback"]["label"], "no_qualifying_window")
        self.assertIsNotNone(fallback_result["fallback"]["window"])
        self.assertIn("gusts exceed max", fallback_result["fallback"]["explanation"])

        # 3b. Every window has missing data -> insufficient_data.
        all_missing = [make_hour(h, precip_in=None) for h in range(7, 13)]
        missing_result = rank_rounds(all_missing)
        self.assertEqual(missing_result["status"], "insufficient_data")
        self.assertEqual(missing_result["fallback"]["label"], "insufficient_data")
        self.assertIsNone(missing_result["fallback"]["window"])
        self.assertIn("Insufficient data", missing_result["fallback"]["explanation"])

    def test_system_prompt_includes_7_day_calendar(self) -> None:
        now = datetime(2026, 12, 29, 17, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
        prompt = _build_system_prompt(now)
        self.assertIn("Tuesday, 2026-12-29", prompt)
        self.assertIn("Saturday=2027-01-02", prompt)
        self.assertIn("Never invent weather values", prompt)

    def test_resolve_target_date_relative_and_ambiguous(self) -> None:
        # Tuesday, December 29, 2026 in San Diego (America/Los_Angeles).
        fixed_now = datetime(2026, 12, 29, 17, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
        self.assertEqual(resolve_target_date("this Saturday", now=fixed_now), "2027-01-02")
        self.assertEqual(resolve_target_date("Saturday", now=fixed_now), "2027-01-02")
        self.assertEqual(resolve_target_date("today", now=fixed_now), "2026-12-29")
        self.assertEqual(resolve_target_date("tomorrow", now=fixed_now), "2026-12-30")
        self.assertEqual(resolve_target_date("2027-01-02", now=fixed_now), "2027-01-02")

        # Ambiguous / unsupported phrases must ask for an explicit YYYY-MM-DD date.
        for bad in ("next Saturday", "this weekend", "12/30/2026", "in a few days", ""):
            with self.assertRaises(ValueError):
                resolve_target_date(bad, now=fixed_now)

        # Tool passes resolved ISO date to fetch_forecast.
        sample_hours = load_fixture_forecasts(FIXTURE_PATH)["scenario-dry-gusts"]
        with patch("agent.resolve_target_date", return_value="2027-01-02") as mock_resolve, patch(
            "agent.fetch_forecast", return_value=sample_hours
        ) as mock_fetch:
            get_golf_weather("Torrey Pines South", "this Saturday")
        mock_resolve.assert_called_once_with("this Saturday")
        _, kwargs = mock_fetch.call_args
        self.assertEqual(kwargs["start_date"], "2027-01-02")
        self.assertEqual(kwargs["end_date"], "2027-01-02")

    def test_round_thresholds_are_configurable(self) -> None:
        scenarios = load_fixture_forecasts(FIXTURE_PATH)
        # Tightening max_gust_mph below 15 disqualifies the 20 mph gust window.
        result = rank_rounds(scenarios["scenario-dry-gusts"], preferences={"max_gust_mph": 15.0})
        self.assertEqual(result["status"], "ok")
        starts = [w["start_time"] for w in result["windows"]]
        self.assertIn("2026-12-30T11:00:00-08:00", starts)
        self.assertNotIn("2026-12-30T07:00:00-08:00", starts)

    def test_trace_rain_formats_without_zero_inches(self) -> None:
        trace_day = [
            {
                "time": f"2026-12-30T{h:02d}:00:00-08:00",
                "wind_mph": 5.0,
                "wind_gust_mph": 8.0,
                "cloud_cover_pct": 20.0,
                "precip_prob": 10.0,
                "precip_in": 0.004 if h == 9 else 0.0,
            }
            for h in range(7, 13)
        ]
        result = rank_rounds(trace_day)
        disq = next(
            w for w in result["disqualified"] if w["start_time"] == "2026-12-30T07:00:00-08:00"
        )
        self.assertIn("rain forecast during round (<0.01 in ending 09:00)", disq["reasons"])


class ComparisonTests(unittest.TestCase):
    @staticmethod
    def _make_day(
        date_str: str = "2027-01-02",
        *,
        wind: float = 6.0,
        gust: float = 10.0,
        cloud: float = 10.0,
        precip_prob: float = 0.0,
        precip_in: float = 0.0,
        hours: range = range(7, 13),
    ) -> list[dict[str, object]]:
        return [
            {
                "time": f"{date_str}T{h:02d}:00:00-08:00",
                "temperature_f": 68.0,
                "wind_mph": wind,
                "wind_gust_mph": gust,
                "cloud_cover_pct": cloud,
                "precip_prob": precip_prob,
                "precip_in": precip_in,
            }
            for h in hours
        ]

    def test_qualifying_course_beats_fallback_course(self) -> None:
        qualifying = self._make_day(wind=5.0, gust=9.0, cloud=15.0, precip_prob=0.0, precip_in=0.0)
        fallback = self._make_day(wind=18.0, gust=30.0, cloud=60.0, precip_prob=40.0, precip_in=0.05)

        def fake_fetch(course: dict[str, object], **_: object) -> list[dict[str, object]]:
            return fallback if course["id"] == "torrey-pines-south" else qualifying

        with patch("agent.fetch_forecast", side_effect=fake_fetch):
            result = compare_golf_weather(
                ["Torrey Pines South", "Willowbrook"], "2027-01-02"
            )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["winner"], "Willowbrook Golf Course")
        self.assertEqual(result["ranked_courses"][0]["course"], "Willowbrook Golf Course")
        self.assertTrue(result["ranked_courses"][0]["qualified"])
        self.assertEqual(result["ranked_courses"][1]["course"], "Torrey Pines South Course")
        self.assertFalse(result["ranked_courses"][1]["qualified"])
        self.assertEqual(result["ranked_courses"][1]["label"], "no_qualifying_window")

    def test_two_qualifying_courses_ordered_independently_of_input_order(self) -> None:
        calmer = self._make_day(wind=6.0, gust=10.0, cloud=30.0)
        gustier = self._make_day(wind=6.0, gust=18.0, cloud=5.0)

        def fake_fetch(course: dict[str, object], **_: object) -> list[dict[str, object]]:
            return calmer if course["id"] == "balboa-park-golf-course" else gustier

        with patch("agent.fetch_forecast", side_effect=fake_fetch):
            forward = compare_golf_weather(
                ["Torrey Pines South", "Balboa Park"], "2027-01-02"
            )
            reversed_order = compare_golf_weather(
                ["Balboa Park", "Torrey Pines South"], "2027-01-02"
            )

        for result in (forward, reversed_order):
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["winner"], "Balboa Park Golf Course")
            self.assertEqual(
                [c["course"] for c in result["ranked_courses"]],
                ["Balboa Park Golf Course", "Torrey Pines South Course"],
            )

    def test_exact_tie_reported_explicitly(self) -> None:
        identical = self._make_day(wind=6.0, gust=10.0, cloud=20.0)
        with patch("agent.fetch_forecast", return_value=identical):
            result = compare_golf_weather(
                ["Willowbrook", "Balboa Park"], "2027-01-02"
            )
        self.assertEqual(result["status"], "tie")
        self.assertIsNone(result["winner"])
        self.assertEqual(
            result["tied_courses"],
            ["Balboa Park Golf Course", "Willowbrook Golf Course"],
        )
        self.assertIn("Exact tie", result["summary"])

    def test_all_fallback_windows_say_none_qualify(self) -> None:
        windy = self._make_day(wind=19.0, gust=30.0, cloud=50.0, precip_prob=30.0)
        rainy = self._make_day(wind=10.0, gust=15.0, cloud=90.0, precip_prob=80.0, precip_in=0.2)

        def fake_fetch(course: dict[str, object], **_: object) -> list[dict[str, object]]:
            return rainy if course["id"] == "willowbrook-golf-course" else windy

        with patch("agent.fetch_forecast", side_effect=fake_fetch):
            result = compare_golf_weather(
                ["Torrey Pines South", "Willowbrook"], "2027-01-02"
            )

        self.assertEqual(result["status"], "fallback")
        self.assertIsNone(result["winner"])
        self.assertIn("No 18-hole (estimated 4-hour) window qualified", result["summary"])
        self.assertTrue(all(not c["qualified"] for c in result["ranked_courses"]))
        self.assertTrue(all(c["label"] == "no_qualifying_window" for c in result["ranked_courses"]))

    def test_forecast_failure_does_not_hide_others_and_no_usable_data_has_no_winner(self) -> None:
        good = self._make_day(wind=5.0, gust=9.0, cloud=10.0)

        def partial_fail(course: dict[str, object], **_: object) -> list[dict[str, object]]:
            if course["id"] == "willowbrook-golf-course":
                raise WeatherError("Open-Meteo HTTP 503")
            return good

        with patch("agent.fetch_forecast", side_effect=partial_fail):
            partial = compare_golf_weather(
                ["Torrey Pines South", "Willowbrook", "Balboa Park"], "2027-01-02"
            )

        self.assertEqual(partial["status"], "tie")
        self.assertEqual(len(partial["ranked_courses"]), 2)
        self.assertEqual(len(partial["forecast_failures"]), 1)
        self.assertEqual(partial["forecast_failures"][0]["course"], "Willowbrook Golf Course")

        with patch("agent.fetch_forecast", side_effect=WeatherError("offline")):
            all_failed = compare_golf_weather(
                ["Torrey Pines South", "Willowbrook"], "2027-01-02"
            )

        self.assertEqual(all_failed["status"], "no_usable_data")
        self.assertIsNone(all_failed["winner"])
        self.assertEqual(all_failed["ranked_courses"], [])
        self.assertEqual(len(all_failed["forecast_failures"]), 2)

    def test_aliases_deduplicate_share_resolved_date_and_cap_at_three(self) -> None:
        fixed_now = datetime(2026, 12, 29, 17, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
        good = self._make_day(date_str="2027-01-02", wind=5.0, gust=9.0, cloud=10.0)

        with patch("agent.resolve_target_date", side_effect=lambda d: resolve_target_date(d, now=fixed_now)) as mock_resolve, patch(
            "agent.fetch_forecast", return_value=good
        ) as mock_fetch:
            result = compare_golf_weather(
                ["torrey south", "tps", "Willowbrook", "Balboa Park"], "this Saturday"
            )

        mock_resolve.assert_called_once_with("this Saturday")
        self.assertEqual(mock_fetch.call_count, 3)
        for call in mock_fetch.call_args_list:
            self.assertEqual(call.kwargs["start_date"], "2027-01-02")
            self.assertEqual(call.kwargs["end_date"], "2027-01-02")
        self.assertEqual(len(result["duplicates_removed"]), 1)
        self.assertEqual(result["duplicates_removed"][0]["query"], "tps")
        self.assertEqual(result["date"], "2027-01-02")

        # Four unique courses must be rejected before any fetch call.
        with patch("agent.fetch_forecast") as mock_fetch_four:
            over_limit = compare_golf_weather(
                ["Torrey Pines South", "Willowbrook", "Balboa Park", "Pebble Beach"],
                "2027-01-02",
            )
        mock_fetch_four.assert_not_called()
        self.assertEqual(over_limit["status"], "too_many_courses")
        self.assertIn("at most 3", over_limit["error"])


class RoundDurationAndCutoffTests(unittest.TestCase):
    @staticmethod
    def _make_day(
        date_str: str = "2027-01-02",
        *,
        dry_hours: set[int] | None = None,
        hours: range = range(7, 19),
    ) -> list[dict[str, object]]:
        records: list[dict[str, object]] = []
        for h in hours:
            is_dry = dry_hours is None or h in dry_hours
            records.append(
                {
                    "time": f"{date_str}T{h:02d}:00:00-08:00",
                    "temperature_f": 68.0,
                    "wind_mph": 5.0 if is_dry else 18.0,
                    "wind_gust_mph": 9.0 if is_dry else 28.0,
                    "cloud_cover_pct": 15.0 if is_dry else 90.0,
                    "precip_prob": 0.0 if is_dry else 80.0,
                    "precip_in": 0.0 if is_dry else 0.15,
                }
            )
        return records

    def test_defaults_preserve_four_hour_behavior(self) -> None:
        hours = self._make_day(dry_hours={7, 8, 9, 10, 11})
        with patch("agent.fetch_forecast", return_value=hours):
            single = get_golf_weather("Willowbrook", "2027-01-02")
            comp = compare_golf_weather(["Willowbrook", "Balboa Park"], "2027-01-02")

        self.assertEqual(single["holes"], 18)
        self.assertEqual(single["estimated_duration_hours"], 4)
        self.assertIsNone(single["finish_by"])
        self.assertEqual(single["windows"][0]["start_time"], "2027-01-02T07:00:00-08:00")
        self.assertEqual(single["windows"][0]["end_time"], "2027-01-02T11:00:00-08:00")

        self.assertEqual(comp["holes"], 18)
        self.assertEqual(comp["estimated_duration_hours"], 4)
        self.assertIsNone(comp["finish_by"])

    def test_dry_1400_start_fits_1600_for_nine_holes_not_18_and_not_1559(self) -> None:
        # Only 14:00-16:00 (precip hours 15:00 and 16:00) is dry; earlier hours are rainy/windy.
        hours = self._make_day(dry_hours={14, 15, 16})

        with patch("agent.fetch_forecast", return_value=hours):
            nine_at_1600 = get_golf_weather(
                "Willowbrook", "2027-01-02", holes=9, finish_by="16:00"
            )
            eighteen_at_1600 = get_golf_weather(
                "Willowbrook", "2027-01-02", holes=18, finish_by="16:00"
            )
            nine_at_1559 = get_golf_weather(
                "Willowbrook", "2027-01-02", holes=9, finish_by="15:59"
            )

        # 9 holes (2h): 14:00 finishes exactly at 16:00 -> allowed.
        self.assertEqual(nine_at_1600["status"], "ok")
        self.assertEqual(nine_at_1600["holes"], 9)
        self.assertEqual(nine_at_1600["estimated_duration_hours"], 2)
        self.assertEqual(nine_at_1600["finish_by"], "16:00")
        self.assertEqual(nine_at_1600["windows"][0]["start_time"], "2027-01-02T14:00:00-08:00")
        self.assertEqual(nine_at_1600["windows"][0]["end_time"], "2027-01-02T16:00:00-08:00")

        # 18 holes (4h): 14:00 would end at 18:00 -> excluded; only earlier bad windows fit 16:00.
        self.assertEqual(eighteen_at_1600["status"], "fallback")
        self.assertEqual(eighteen_at_1600["windows"], [])
        self.assertLessEqual(eighteen_at_1600["fallback"]["window"]["end_time"], "2027-01-02T16:00:00-08:00")

        # 9 holes (2h) with 15:59 cutoff: 14:00-16:00 exceeds cutoff by 1 minute -> excluded.
        self.assertEqual(nine_at_1559["status"], "fallback")
        self.assertEqual(nine_at_1559["windows"], [])
        self.assertLessEqual(nine_at_1559["fallback"]["window"]["end_time"], "2027-01-02T15:59:00-08:00")

    def test_schedule_conflict_is_separate_from_fallback_and_insufficient_data(self) -> None:
        # 1. Weather fallback never exceeds cutoff.
        wet_day = self._make_day(dry_hours=set())
        fb = rank_rounds(wet_day, preferences={"round_hours": 2, "finish_by_minutes": 16 * 60})
        self.assertEqual(fb["status"], "fallback")
        self.assertLessEqual(fb["fallback"]["window"]["end_time"], "2027-01-02T16:00:00-08:00")

        # 2. Sparse day where no candidate fits the schedule -> schedule_conflict (not insufficient_data).
        late_only = self._make_day(dry_hours={15, 16, 17}, hours=range(15, 19))
        conflict = rank_rounds(late_only, preferences={"round_hours": 2, "finish_by_minutes": 16 * 60})
        self.assertEqual(conflict["status"], "schedule_conflict")
        self.assertEqual(conflict["fallback"]["label"], "schedule_conflict")
        self.assertIsNone(conflict["fallback"]["window"])
        self.assertIn("Schedule conflict", conflict["fallback"]["explanation"])

        # 3. Cutoff too tight for any start from 07:00 -> schedule_conflict without fetch.
        with patch("agent.fetch_forecast") as mock_fetch:
            too_tight = get_golf_weather(
                "Willowbrook", "2027-01-02", holes=18, finish_by="10:00"
            )
        mock_fetch.assert_not_called()
        self.assertEqual(too_tight["status"], "schedule_conflict")
        self.assertEqual(too_tight["fallback"]["label"], "schedule_conflict")
        self.assertIsNone(too_tight["fallback"]["window"])

        # 4. Candidate fits schedule but forecast hours/fields are missing -> insufficient_data preserved.
        missing_day = [
            {
                "time": f"2027-01-02T{h:02d}:00:00-08:00",
                "temperature_f": 68.0,
                "wind_mph": 5.0,
                "wind_gust_mph": 9.0,
                "cloud_cover_pct": 15.0,
                "precip_prob": 0.0,
                "precip_in": None,
            }
            for h in range(7, 13)
        ]
        insufficient = rank_rounds(
            missing_day, preferences={"round_hours": 2, "finish_by_minutes": 16 * 60}
        )
        self.assertEqual(insufficient["status"], "insufficient_data")
        self.assertEqual(insufficient["fallback"]["label"], "insufficient_data")
        self.assertIsNone(insufficient["fallback"]["window"])

    def test_parse_finish_by_variants_and_errors(self) -> None:
        self.assertEqual(parse_finish_by("4 p.m."), (16 * 60, "16:00"))
        self.assertEqual(parse_finish_by("4pm"), (16 * 60, "16:00"))
        self.assertEqual(parse_finish_by("4:00 PM"), (16 * 60, "16:00"))
        self.assertEqual(parse_finish_by("4:30 PM"), (16 * 60 + 30, "16:30"))
        self.assertEqual(parse_finish_by("16:00"), (16 * 60, "16:00"))
        self.assertEqual(parse_finish_by("15:59"), (15 * 60 + 59, "15:59"))
        self.assertEqual(parse_finish_by("12 pm"), (12 * 60, "12:00"))
        self.assertEqual(parse_finish_by("9:15 a.m."), (9 * 60 + 15, "09:15"))

        for bad in ("by 4", "4", "16", "before dark", "sunset", "25:00", "13:00 PM", "", True, 16):
            with self.assertRaises(ValueError):
                parse_finish_by(bad)  # type: ignore[arg-type]

    def test_both_tools_apply_holes_and_finish_by_consistently(self) -> None:
        # Willowbrook is dry 14:00-16:00; Balboa Park only has late hours (schedule conflict).
        willowbrook_day = self._make_day(dry_hours={14, 15, 16})
        balboa_late = self._make_day(dry_hours={15, 16, 17}, hours=range(15, 19))

        def fake_fetch(course: dict[str, object], **_: object) -> list[dict[str, object]]:
            return willowbrook_day if course["id"] == "willowbrook-golf-course" else balboa_late

        with patch("agent.fetch_forecast", side_effect=fake_fetch):
            comp = compare_golf_weather(
                ["Willowbrook", "Balboa Park"],
                "2027-01-02",
                holes=9,
                finish_by="4 p.m.",
            )
            single = get_golf_weather(
                "Willowbrook",
                "2027-01-02",
                holes=9,
                finish_by="4 p.m.",
            )

        self.assertEqual(comp["status"], "ok")
        self.assertEqual(comp["winner"], "Willowbrook Golf Course")
        self.assertEqual(comp["holes"], 9)
        self.assertEqual(comp["estimated_duration_hours"], 2)
        self.assertEqual(comp["finish_by"], "16:00")
        self.assertEqual(len(comp["ranked_courses"]), 1)
        self.assertEqual(
            comp["ranked_courses"][0]["best_window"]["end_time"], "2027-01-02T16:00:00-08:00"
        )
        # Schedule conflict stays visible but unranked.
        self.assertEqual(len(comp["schedule_conflicts"]), 1)
        self.assertEqual(comp["schedule_conflicts"][0]["course"], "Balboa Park Golf Course")
        self.assertEqual(comp["insufficient_data"], [])

        self.assertEqual(single["status"], "ok")
        self.assertEqual(single["holes"], 9)
        self.assertEqual(single["estimated_duration_hours"], 2)
        self.assertEqual(single["finish_by"], "16:00")
        self.assertEqual(single["windows"][0]["start_time"], "2027-01-02T14:00:00-08:00")
        self.assertEqual(single["windows"][0]["end_time"], "2027-01-02T16:00:00-08:00")

    def test_compare_fallback_summary_uses_requested_holes(self) -> None:
        wet_day = self._make_day(dry_hours=set())
        with patch("agent.fetch_forecast", return_value=wet_day):
            comp = compare_golf_weather(
                ["Willowbrook", "Balboa Park"],
                "2027-01-02",
                holes=9,
                finish_by="16:00",
            )
        self.assertEqual(comp["status"], "fallback")
        self.assertIn("No 9-hole (estimated 2-hour) window qualified", comp["summary"])

    def test_invalid_holes_or_ambiguous_cutoff_trigger_no_forecast_requests(self) -> None:
        with patch("agent.fetch_forecast") as mock_fetch:
            bad_holes = get_golf_weather("Willowbrook", "2027-01-02", holes=12)
            bool_holes = compare_golf_weather(["Willowbrook"], "2027-01-02", holes=True)  # type: ignore[arg-type]
            by_four = compare_golf_weather(["Willowbrook"], "2027-01-02", finish_by="by 4")
            bare_16 = get_golf_weather("Willowbrook", "2027-01-02", finish_by="16")
            bare_16_cmp = compare_golf_weather(["Willowbrook"], "2027-01-02", finish_by="16")
            before_dark = compare_golf_weather(
                ["Willowbrook"], "2027-01-02", finish_by="before dark"
            )
        mock_fetch.assert_not_called()
        for resp in (bad_holes, bool_holes, by_four, bare_16, bare_16_cmp, before_dark):
            self.assertIn("error", resp)


class FavoritesTests(unittest.TestCase):
    @staticmethod
    def _make_day(
        date_str: str = "2027-01-02",
        *,
        wind: float = 6.0,
        gust: float = 10.0,
        cloud: float = 15.0,
        precip_prob: float = 0.0,
        precip_in: float = 0.0,
        hours: range = range(7, 19),
    ) -> list[dict[str, object]]:
        return [
            {
                "time": f"{date_str}T{h:02d}:00:00-08:00",
                "temperature_f": 68.0,
                "wind_mph": wind,
                "wind_gust_mph": gust,
                "cloud_cover_pct": cloud,
                "precip_prob": precip_prob,
                "precip_in": precip_in,
            }
            for h in hours
        ]

    def test_valid_favorites_use_existing_comparison_path_and_forward_options(self) -> None:
        fixed_now = datetime(2026, 12, 29, 17, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
        calmer = self._make_day(wind=5.0, gust=8.0, cloud=10.0)
        gustier = self._make_day(wind=8.0, gust=18.0, cloud=20.0)

        def fake_fetch(course: dict[str, object], **_: object) -> list[dict[str, object]]:
            return calmer if course["id"] == "balboa-park-golf-course" else gustier

        with tempfile.TemporaryDirectory() as tmpdir:
            fav_path = Path(tmpdir) / "favorites.json"
            fav_path.write_text(
                json.dumps(["willowbrook-golf-course", "balboa-park-golf-course"]),
                encoding="utf-8",
            )
            with patch("agent.DEFAULT_FAVORITES_PATH", fav_path), patch(
                "agent.resolve_target_date",
                side_effect=lambda d: resolve_target_date(d, now=fixed_now),
            ) as mock_resolve, patch("agent.fetch_forecast", side_effect=fake_fetch) as mock_fetch:
                result = compare_golf_weather(
                    ["favorites"], "this Saturday", holes=9, finish_by="4 p.m."
                )

            mock_resolve.assert_called_once_with("this Saturday")
            self.assertEqual(mock_fetch.call_count, 2)
            fetched_ids = [call.args[0]["id"] for call in mock_fetch.call_args_list]
            self.assertEqual(fetched_ids, ["willowbrook-golf-course", "balboa-park-golf-course"])
            for call in mock_fetch.call_args_list:
                self.assertEqual(call.kwargs["start_date"], "2027-01-02")
                self.assertEqual(call.kwargs["end_date"], "2027-01-02")

            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["winner"], "Balboa Park Golf Course")
            self.assertEqual(result["date"], "2027-01-02")
            self.assertEqual(result["holes"], 9)
            self.assertEqual(result["estimated_duration_hours"], 2)
            self.assertEqual(result["finish_by"], "16:00")
            self.assertEqual(
                [c["course"] for c in result["ranked_courses"]],
                ["Balboa Park Golf Course", "Willowbrook Golf Course"],
            )

            # Case-insensitive sentinel and schedule conflict without fetching.
            with patch("agent.DEFAULT_FAVORITES_PATH", fav_path), patch(
                "agent.fetch_forecast"
            ) as mock_conflict_fetch:
                conflict = compare_golf_weather(
                    ["Favorites"], "2027-01-02", holes=18, finish_by="10:00"
                )
            mock_conflict_fetch.assert_not_called()
            self.assertEqual(conflict["status"], "schedule_conflict")
            self.assertEqual(len(conflict["schedule_conflicts"]), 2)

    def test_missing_or_invalid_favorites_return_error_with_zero_fetches(self) -> None:
        invalid_payloads: list[tuple[str, str]] = [
            ("malformed json", "{not-json"),
            ("non-list json", json.dumps({"courses": ["willowbrook-golf-course"]})),
            ("empty list", json.dumps([])),
            (
                "over cap",
                json.dumps(
                    [
                        "willowbrook-golf-course",
                        "balboa-park-golf-course",
                        "torrey-pines-south",
                        "pebble-beach",
                    ]
                ),
            ),
            (
                "duplicate id",
                json.dumps(["willowbrook-golf-course", "willowbrook-golf-course"]),
            ),
            ("unknown id", json.dumps(["does-not-exist"])),
            ("alias instead of canonical id", json.dumps(["torrey south"])),
            ("non-string entry", json.dumps([123])),
            ("empty string entry", json.dumps(["   "])),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "missing-favorites.json"
            with patch("agent.DEFAULT_FAVORITES_PATH", missing_path), patch(
                "agent.fetch_forecast"
            ) as mock_fetch:
                missing_resp = compare_golf_weather(["favorites"], "2027-01-02")
            mock_fetch.assert_not_called()
            self.assertIn("error", missing_resp)
            self.assertIn("not found", missing_resp["error"].lower())

            for label, payload in invalid_payloads:
                with self.subTest(case=label):
                    fav_path = Path(tmpdir) / "favorites.json"
                    fav_path.write_text(payload, encoding="utf-8")
                    with patch("agent.DEFAULT_FAVORITES_PATH", fav_path), patch(
                        "agent.fetch_forecast"
                    ) as mock_fetch:
                        resp = compare_golf_weather(["favorites"], "2027-01-02")
                    mock_fetch.assert_not_called()
                    self.assertIn("error", resp)

            # Mixing 'favorites' with explicit course names is rejected without fetching.
            with patch("agent.DEFAULT_FAVORITES_PATH", missing_path), patch(
                "agent.fetch_forecast"
            ) as mock_fetch:
                mixed_resp = compare_golf_weather(["favorites", "Balboa Park"], "2027-01-02")
            mock_fetch.assert_not_called()
            self.assertIn("error", mixed_resp)

    def test_named_course_comparison_works_without_favorites_configured(self) -> None:
        day = self._make_day(wind=5.0, gust=9.0, cloud=10.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "favorites.json"
            with patch("agent.DEFAULT_FAVORITES_PATH", missing_path), patch(
                "agent.fetch_forecast", return_value=day
            ) as mock_fetch:
                result = compare_golf_weather(
                    ["Willowbrook", "Balboa Park"], "2027-01-02", holes=9, finish_by="16:00"
                )
        self.assertEqual(mock_fetch.call_count, 2)
        self.assertEqual(result["status"], "tie")
        self.assertEqual(result["holes"], 9)
        self.assertEqual(result["finish_by"], "16:00")

    def test_main_renders_captured_favorites_fixture_without_model_paraphrase(self) -> None:
        fixture_path = ROOT / "tests" / "fixtures" / "favorites_comparison_sample.json"
        captured = json.loads(fixture_path.read_text(encoding="utf-8"))
        paraphrase = (
            "MODEL_PARAPHRASE: Rain probability exceeding 94%, wind exceeding 22.4 mph, "
            "gusts exceeding 27 mph."
        )

        def fake_agent(_prompt: str) -> str:
            agent_mod._LAST_FAVORITES_RESULT = captured
            return paraphrase

        buf = StringIO()
        with patch("agent.build_agent", return_value=fake_agent), redirect_stdout(buf):
            rc = agent_main(
                [
                    "Which of my favorite courses has the best weather for nine holes "
                    "this Saturday? I need to finish by 4 p.m."
                ]
            )
        self.assertEqual(rc, 0)
        output = buf.getvalue()

        # Model paraphrase must not appear alongside the rendered result.
        self.assertNotIn("MODEL_PARAPHRASE", output)
        self.assertNotIn("exceeding", output.lower())
        self.assertNotIn("exceeds", output.lower())
        self.assertNotIn(">", output)

        # Every checked course and its exact peak rain probability is preserved.
        self.assertIn("Mission Bay Golf Course: 94% peak rain probability", output)
        self.assertIn("The Loma Club: 96% peak rain probability", output)
        self.assertIn("Balboa Park 9-Hole Course: 97% peak rain probability", output)

        # Exact wind and gust values without rounding or greater-than claims.
        self.assertIn("22.4 mph average wind", output)
        self.assertIn("26.6 mph peak gusts", output)
        self.assertNotIn("27 mph", output)

        # Shared unqualified fallback time printed once, with cutoff/preference note once.
        self.assertEqual(output.count("8:00–10:00 a.m."), 1)
        self.assertIn("unqualified fallback", output.lower())
        self.assertEqual(
            output.count(
                "These unqualified fallback windows fit the 4 p.m. cutoff "
                "but miss your weather preferences."
            ),
            1,
        )

    def test_main_keeps_model_output_for_non_favorites_queries(self) -> None:
        model_text = "Named course model response."

        def fake_agent(_prompt: str) -> str:
            return model_text

        buf = StringIO()
        with patch("agent.build_agent", return_value=fake_agent), redirect_stdout(buf):
            rc = agent_main(["Compare Willowbrook and Balboa Park on 2027-01-02"])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue().strip(), model_text)


class BookingLinkTests(unittest.TestCase):
    @staticmethod
    def _make_day(
        date_str: str = "2027-01-02",
        *,
        wind: float = 5.0,
        gust: float = 9.0,
        cloud: float = 15.0,
        precip_prob: float = 0.0,
        precip_in: float = 0.0,
        hours: range = range(7, 15),
    ) -> list[dict[str, object]]:
        return [
            {
                "time": f"{date_str}T{h:02d}:00:00-08:00",
                "temperature_f": 68.0,
                "wind_mph": wind,
                "wind_gust_mph": gust,
                "cloud_cover_pct": cloud,
                "precip_prob": precip_prob,
                "precip_in": precip_in,
            }
            for h in hours
        ]

    @staticmethod
    def _sample_catalog() -> list[dict[str, object]]:
        return [
            {
                "id": "balboa-park-golf-course",
                "name": "Balboa Park Golf Course",
                "aliases": ["balboa park", "balboa park 18"],
                "location": "San Diego, CA",
                "latitude": 32.7257622,
                "longitude": -117.137457,
                "timezone": "America/Los_Angeles",
                "verified": True,
                "booking_url": "https://example.invalid/balboa-18",
            },
            {
                "id": "balboa-park-9-hole-course",
                "name": "Balboa Park 9-Hole Course",
                "aliases": ["balboa park 9", "balboa park executive"],
                "location": "San Diego, CA",
                "latitude": 32.7257622,
                "longitude": -117.137457,
                "timezone": "America/Los_Angeles",
                "verified": True,
                "booking_url": "https://example.invalid/balboa-9",
            },
            {
                "id": "mission-bay-golf-course",
                "name": "Mission Bay Golf Course",
                "aliases": ["mission bay"],
                "location": "San Diego, CA",
                "latitude": 32.7988753,
                "longitude": -117.2171495,
                "timezone": "America/Los_Angeles",
                "verified": True,
                "booking_url": "https://example.invalid/mission-bay",
            },
        ]

    def test_alias_resolves_exact_canonical_booking_url_without_mixing_balboa_entries(self) -> None:
        catalog = self._sample_catalog()
        day = self._make_day()

        with patch("agent.load_courses", return_value=catalog), patch(
            "agent.fetch_forecast", return_value=day
        ), patch("weather._OPENER.open") as mock_open:
            nine_result = get_golf_weather("balboa park 9", "2027-01-02", holes=9)
            eighteen_result = get_golf_weather("balboa park 18", "2027-01-02", holes=18)

            self.assertEqual(nine_result["course_id"], "balboa-park-9-hole-course")
            self.assertEqual(eighteen_result["course_id"], "balboa-park-golf-course")
            # URL is never returned inside the tool payload to the model.
            self.assertNotIn("booking_url", nine_result)
            self.assertNotIn("booking_url", eighteen_result)

            nine_links = format_booking_links(nine_result, catalog=catalog)
            eighteen_links = format_booking_links(eighteen_result, catalog=catalog)

        mock_open.assert_not_called()
        self.assertIn("Check tee-time availability — https://example.invalid/balboa-9", nine_links)
        self.assertNotIn("balboa-18", nine_links)
        self.assertIn("Check tee-time availability — https://example.invalid/balboa-18", eighteen_links)
        self.assertNotIn("balboa-9", eighteen_links)

    def test_favorites_named_comparison_and_single_course_cli_render_each_link_once(self) -> None:
        catalog = self._sample_catalog()
        calmer = self._make_day(wind=5.0, gust=8.0, cloud=10.0)
        breezier = self._make_day(wind=9.0, gust=15.0, cloud=25.0)

        def fake_fetch(course: dict[str, object], **_: object) -> list[dict[str, object]]:
            return calmer if course["id"] == "mission-bay-golf-course" else breezier

        with tempfile.TemporaryDirectory() as tmpdir:
            fav_path = Path(tmpdir) / "favorites.json"
            fav_path.write_text(
                json.dumps(["mission-bay-golf-course", "balboa-park-9-hole-course"]),
                encoding="utf-8",
            )
            with patch("agent.DEFAULT_FAVORITES_PATH", fav_path), patch(
                "agent.load_courses", return_value=catalog
            ), patch("agent.fetch_forecast", side_effect=fake_fetch), patch(
                "weather._OPENER.open"
            ) as mock_open:
                # 1. Favorites comparison via deterministic renderer
                fav_result = compare_golf_weather(["favorites"], "2027-01-02", holes=9)
                fav_output = format_favorites_comparison(fav_result, catalog=catalog)
                self.assertEqual(fav_output.count("https://example.invalid/mission-bay"), 1)
                self.assertEqual(fav_output.count("https://example.invalid/balboa-9"), 1)
                self.assertNotIn("https://example.invalid/balboa-18", fav_output)
                self.assertIn(
                    "- Mission Bay Golf Course: Check tee-time availability — https://example.invalid/mission-bay",
                    fav_output,
                )
                self.assertIn(
                    "- Balboa Park 9-Hole Course: Check tee-time availability — https://example.invalid/balboa-9",
                    fav_output,
                )

                # 2. Named comparison via main(): preserves model output and appends links once
                def fake_named_agent(_prompt: str) -> str:
                    compare_golf_weather(
                        ["mission bay", "balboa park 9"], "2027-01-02", holes=9
                    )
                    return "MODEL_NAMED_COMPARISON_OUTPUT"

                named_buf = StringIO()
                with patch("agent.build_agent", return_value=fake_named_agent), redirect_stdout(named_buf):
                    rc_named = agent_main(["Compare Mission Bay and Balboa Park 9 on 2027-01-02"])
                self.assertEqual(rc_named, 0)
                named_out = named_buf.getvalue()
                self.assertTrue(named_out.startswith("MODEL_NAMED_COMPARISON_OUTPUT\n\nBooking links:\n"))
                self.assertEqual(named_out.count("https://example.invalid/mission-bay"), 1)
                self.assertEqual(named_out.count("https://example.invalid/balboa-9"), 1)
                self.assertNotIn("https://example.invalid/balboa-18", named_out)

                # 3. Single-course via main(): preserves model output and appends link once
                def fake_single_agent(_prompt: str) -> str:
                    get_golf_weather("balboa park 9", "2027-01-02", holes=9)
                    return "MODEL_SINGLE_OUTPUT"

                single_buf = StringIO()
                with patch("agent.build_agent", return_value=fake_single_agent), redirect_stdout(single_buf):
                    rc_single = agent_main(["When should I play Balboa Park 9 on 2027-01-02?"])
                self.assertEqual(rc_single, 0)
                single_out = single_buf.getvalue()
                self.assertTrue(single_out.startswith("MODEL_SINGLE_OUTPUT\n\nBooking links:\n"))
                self.assertEqual(single_out.count("https://example.invalid/balboa-9"), 1)
                self.assertNotIn("https://example.invalid/balboa-18", single_out)

            mock_open.assert_not_called()

    def test_missing_or_invalid_booking_urls_do_not_alter_weather_result(self) -> None:
        invalid_urls: list[object] = [
            None,
            123,
            "",
            "   ",
            "http://example.invalid/insecure",
            "https:///no-host",
            "https://user:pass@example.invalid/book",
            "https://user@example.invalid/book",
            "https://@example.invalid/book",
            "javascript:alert(1)",
            " https://example.invalid/padded ",
            "https://example.invalid/has space",
        ]
        for bad in invalid_urls:
            with self.subTest(bad_url=bad):
                self.assertIsNone(validate_booking_url(bad))

        self.assertEqual(
            validate_booking_url("https://example.invalid/tee-times?course=9"),
            "https://example.invalid/tee-times?course=9",
        )

        # Missing or malformed catalog entries omit links while leaving weather results identical.
        valid_catalog = self._sample_catalog()
        bad_catalog = [dict(c) for c in valid_catalog]
        del bad_catalog[0]["booking_url"]  # missing
        bad_catalog[1]["booking_url"] = "https://user:pass@example.invalid/balboa-9"  # credentials
        bad_catalog[2]["booking_url"] = "http://example.invalid/mission-bay"  # non-https
        day = self._make_day()

        with patch("agent.fetch_forecast", return_value=day), patch("weather._OPENER.open") as mock_open:
            with patch("agent.load_courses", return_value=valid_catalog):
                good_res = compare_golf_weather(
                    ["balboa park 18", "balboa park 9", "mission bay"], "2027-01-02"
                )
            with patch("agent.load_courses", return_value=bad_catalog):
                bad_res = compare_golf_weather(
                    ["balboa park 18", "balboa park 9", "mission bay"], "2027-01-02"
                )

        mock_open.assert_not_called()
        self.assertEqual(good_res, bad_res)
        self.assertEqual(format_booking_links(bad_res, catalog=bad_catalog), "")

    def test_unqualified_fallback_stays_unqualified_and_no_window_omits_links(self) -> None:
        catalog = self._sample_catalog()
        wet_day = self._make_day(wind=20.0, gust=30.0, cloud=90.0, precip_prob=90.0, precip_in=0.2)

        with patch("agent.load_courses", return_value=catalog), patch(
            "agent.fetch_forecast", return_value=wet_day
        ), patch("weather._OPENER.open") as mock_open:
            fb_single = get_golf_weather("balboa park 9", "2027-01-02", holes=9)
            fb_comp = compare_golf_weather(
                ["balboa park 9", "mission bay"], "2027-01-02", holes=9, finish_by="4 p.m."
            )
            conflict = get_golf_weather("balboa park 9", "2027-01-02", holes=18, finish_by="10:00")

        mock_open.assert_not_called()

        fb_single_links = format_booking_links(fb_single, catalog=catalog)
        self.assertIn("Check tee-time availability", fb_single_links)
        self.assertIn("unqualified fallback", fb_single_links.lower())
        self.assertIn("not a recommendation to book", fb_single_links.lower())
        self.assertIn("https://example.invalid/balboa-9", fb_single_links)

        fb_comp_out = format_favorites_comparison(fb_comp, catalog=catalog)
        self.assertIn("unqualified fallback", fb_comp_out.lower())
        self.assertEqual(fb_comp_out.count("https://example.invalid/balboa-9"), 1)
        self.assertEqual(fb_comp_out.count("https://example.invalid/mission-bay"), 1)
        self.assertIn("Check tee-time availability", fb_comp_out)
        self.assertIn("not a recommendation to book", fb_comp_out.lower())

        # Schedule conflicts, insufficient data, and forecast failures emit no booking links.
        self.assertEqual(format_booking_links(conflict, catalog=catalog), "")
        no_window_comp = {
            "status": "no_usable_data",
            "ranked_courses": [],
            "schedule_conflicts": [
                {"course": "Balboa Park 9-Hole Course", "course_id": "balboa-park-9-hole-course", "reason": "too tight"}
            ],
            "insufficient_data": [
                {"course": "Mission Bay Golf Course", "course_id": "mission-bay-golf-course", "reason": "missing"}
            ],
            "forecast_failures": [
                {"course": "Balboa Park Golf Course", "error": "offline"}
            ],
        }
        self.assertEqual(format_booking_links(no_window_comp, catalog=catalog), "")

    def test_single_course_fallback_main_renders_deterministic_cutoff_distinction(self) -> None:
        catalog = self._sample_catalog()
        # Fallback window 07:00-11:00 (18 holes) ends well before the 4 p.m. cutoff,
        # but fails configured rain/gust weather preferences.
        wet_day = self._make_day(wind=20.0, gust=30.0, cloud=90.0, precip_prob=90.0, precip_in=0.2)

        def fake_agent(_prompt: str) -> str:
            get_golf_weather("balboa park 9", "2027-01-02", holes=18, finish_by="4 p.m.")
            return (
                "Weather conditions prevent safe play. "
                "No window meets your finish-by cutoff or weather preferences."
            )

        buf = StringIO()
        with patch("agent.load_courses", return_value=catalog), patch(
            "agent.fetch_forecast", return_value=wet_day
        ), patch("agent.build_agent", return_value=fake_agent), patch(
            "weather._OPENER.open"
        ) as mock_open, redirect_stdout(buf):
            rc = agent_main(["When should I play Balboa Park 9 on 2027-01-02 finishing by 4 p.m.?"])

        mock_open.assert_not_called()
        self.assertEqual(rc, 0)
        output = buf.getvalue()
        self.assertNotIn("safe play", output.lower())
        self.assertNotIn("cutoff or weather preferences", output.lower())
        self.assertIn("unqualified fallback 7:00–11:00 a.m.", output)
        self.assertIn(
            "The fallback finishes before your 4 p.m. cutoff, but it does not meet your weather preferences.",
            output,
        )
        self.assertIn("Check tee-time availability — https://example.invalid/balboa-9", output)
        self.assertEqual(output.count("https://example.invalid/balboa-9"), 1)

    def test_single_course_fallback_exact_cutoff_and_no_cutoff_wording(self) -> None:
        catalog = self._sample_catalog()
        base_result = {
            "course": "Balboa Park 9-Hole Course",
            "course_id": "balboa-park-9-hole-course",
            "date": "2027-01-02",
            "holes": 9,
            "estimated_duration_hours": 2,
            "status": "fallback",
            "windows": [],
            "fallback": {
                "label": "no_qualifying_window",
                "window": {
                    "start_time": "2027-01-02T14:00:00-08:00",
                    "end_time": "2027-01-02T16:00:00-08:00",
                    "qualified": False,
                    "complete": True,
                    "metrics": {
                        "total_precip_in": 0.2,
                        "max_precip_in_per_hour": 0.1,
                        "max_precip_prob": 90.0,
                        "avg_wind_mph": 20.0,
                        "max_gust_mph": 30.0,
                        "avg_cloud_cover_pct": 90.0,
                    },
                    "reasons": ["gusts exceed max (30 mph > 22 mph)"],
                },
                "explanation": "No 2-hour window qualified.",
            },
        }

        exact_cutoff = format_single_course_fallback(
            {**base_result, "finish_by": "16:00"}, catalog=catalog
        )
        self.assertIn(
            "The fallback fits your 4 p.m. cutoff, but it does not meet your weather preferences.",
            exact_cutoff,
        )
        self.assertNotIn("finishes before", exact_cutoff)
        self.assertIn("unqualified fallback 2:00–4:00 p.m.", exact_cutoff)
        self.assertIn("Check tee-time availability — https://example.invalid/balboa-9", exact_cutoff)

        no_cutoff = format_single_course_fallback(
            {**base_result, "finish_by": None}, catalog=catalog
        )
        self.assertIn(
            "This is an unqualified fallback window that does not meet your weather preferences.",
            no_cutoff,
        )
        self.assertNotIn("cutoff", no_cutoff.lower())
        self.assertIn("Check tee-time availability — https://example.invalid/balboa-9", no_cutoff)

    def test_real_catalog_balboa_ids_print_distinct_exact_booking_urls(self) -> None:
        courses = load_courses(COURSES_PATH)
        by_id = {c["id"]: c for c in courses}
        expected_18 = "https://foreupsoftware.com/index.php/booking/19348/1470#/teetimes"
        expected_9 = "https://foreupsoftware.com/index.php/booking/19348/1470#/teetimes"
        self.assertEqual(by_id["balboa-park-golf-course"]["booking_url"], expected_18)
        self.assertEqual(by_id["balboa-park-9-hole-course"]["booking_url"], expected_9)

        day = self._make_day()
        with patch("agent.fetch_forecast", return_value=day), patch("weather._OPENER.open") as mock_open:
            res_18 = get_golf_weather("balboa park 18", "2027-01-02", holes=18)
            res_9 = get_golf_weather("balboa park 9", "2027-01-02", holes=9)
            links_18 = format_booking_links(res_18, catalog=courses)
            links_9 = format_booking_links(res_9, catalog=courses)

        mock_open.assert_not_called()
        self.assertEqual(res_18["course_id"], "balboa-park-golf-course")
        self.assertEqual(res_18["course"], "Balboa Park Golf Course")
        self.assertEqual(res_9["course_id"], "balboa-park-9-hole-course")
        self.assertEqual(res_9["course"], "Balboa Park 9-Hole Course")
        self.assertIn(f"Check tee-time availability — {expected_18}", links_18)
        self.assertIn(f"Check tee-time availability — {expected_9}", links_9)


class SavedRoundRecheckTests(unittest.TestCase):
    @staticmethod
    def _make_day(
        date: str = "2027-01-02",
        *,
        overrides: dict[int, dict[str, float | None]] | None = None,
    ) -> list[dict[str, object]]:
        hours: list[dict[str, object]] = []
        overrides = overrides or {}
        for h in range(7, 19):
            entry: dict[str, object] = {
                "time": f"{date}T{h:02d}:00",
                "temperature_f": 68.0,
                "wind_mph": 6.0,
                "wind_gust_mph": 10.0,
                "cloud_cover_pct": 15.0,
                "precip_prob": 5.0,
                "precip_in": 0.0,
            }
            if h in overrides:
                entry.update(overrides[h])
            hours.append(entry)
        return hours

    @staticmethod
    def _make_api_payload(
        date: str = "2027-01-02",
        *,
        hours: range = range(7, 19),
        null_overrides: dict[int, dict[str, object]] | None = None,
    ) -> dict[str, object]:
        times = [f"{date}T{h:02d}:00" for h in hours]
        null_overrides = null_overrides or {}
        payload: dict[str, object] = {
            "timezone": DEFAULT_TIMEZONE,
            "hourly_units": {
                "temperature_2m": "°F",
                "wind_speed_10m": "mph",
                "wind_gusts_10m": "mph",
                "cloud_cover": "%",
                "precipitation_probability": "%",
                "precipitation": "inch",
            },
            "hourly": {
                "time": times,
                "temperature_2m": [null_overrides.get(h, {}).get("temperature_2m", 68.0) for h in hours],
                "wind_speed_10m": [null_overrides.get(h, {}).get("wind_speed_10m", 6.0) for h in hours],
                "wind_gusts_10m": [null_overrides.get(h, {}).get("wind_gusts_10m", 10.0) for h in hours],
                "cloud_cover": [null_overrides.get(h, {}).get("cloud_cover", 15.0) for h in hours],
                "precipitation_probability": [
                    null_overrides.get(h, {}).get("precipitation_probability", 5.0) for h in hours
                ],
                "precipitation": [null_overrides.get(h, {}).get("precipitation", 0.0) for h in hours],
            },
        }
        return payload

    def test_api_nulls_for_precip_and_wind_preserved_and_cannot_qualify(self) -> None:
        payload = self._make_api_payload(
            null_overrides={
                10: {"wind_speed_10m": None, "precipitation_probability": None},
                14: {"precipitation": None},
                11: {"temperature_2m": None},
            }
        )
        normalized = normalize_open_meteo_hourly(payload)
        by_hour = {entry["time"]: entry for entry in normalized}

        # Null wind/precip fields must stay None rather than coercing to 0.0.
        self.assertIsNone(by_hour["2027-01-02T10:00"]["wind_mph"])
        self.assertIsNone(by_hour["2027-01-02T10:00"]["precip_prob"])
        self.assertIsNone(by_hour["2027-01-02T14:00"]["precip_in"])
        # Unrelated temperature_2m handling stays unchanged.
        self.assertEqual(by_hour["2027-01-02T11:00"]["temperature_f"], 0.0)

        # Shared evaluator must mark 10:00-14:00 incomplete and unqualified.
        evaluated = agent_mod.evaluate_round_window(normalized, "2027-01-02T10:00:00-08:00")
        self.assertFalse(evaluated["complete"])
        self.assertFalse(evaluated["qualified"])
        self.assertIsNone(evaluated["metrics"])
        joined = " ".join(evaluated["reasons"])
        self.assertIn("missing wind_mph at 2027-01-02T10:00", joined)
        self.assertIn("missing precip_prob at 2027-01-02T10:00", joined)
        self.assertIn("missing precip_in at 2027-01-02T14:00", joined)

        # Ranking must also keep that window disqualified.
        ranked = rank_rounds(normalized)
        for win in ranked["windows"]:
            self.assertNotEqual(win["start_time"], "2027-01-02T10:00:00-08:00")

    def test_recheck_still_qualifies_and_honors_saved_preferences(self) -> None:
        courses = load_courses(COURSES_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "saved_round.json"
            saved = agent_mod.save_round(
                "torrey-pines-south",
                "2027-01-02",
                holes=9,
                finish_by="16:00",
                start_time="10:00",
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: self._make_day(),
            )
            self.assertEqual(saved["status"], "saved")
            self.assertTrue(save_path.exists())

            # Lower max_wind_mph in saved preferences to prove recheck uses saved prefs.
            data = json.loads(save_path.read_text(encoding="utf-8"))
            data["preferences"]["max_wind_mph"] = 8.0
            save_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

            ok_res = agent_mod.recheck_saved_round(
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: self._make_day(overrides={10: {"wind_mph": 7.0}, 11: {"wind_mph": 7.0}}),
            )
            self.assertEqual(ok_res["status"], "still_qualifies")
            self.assertEqual(ok_res["exit_code"], 0)
            self.assertIn("Still qualifies", agent_mod.format_recheck_result(ok_res))

            # Wind avg 9.0 passes default 15 mph but must fail saved 8.0 mph.
            fail_res = agent_mod.recheck_saved_round(
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: self._make_day(overrides={10: {"wind_mph": 9.0}, 11: {"wind_mph": 9.0}}),
            )
            self.assertEqual(fail_res["status"], "no_longer_qualifies")
            self.assertEqual(fail_res["exit_code"], 0)

    def test_recheck_no_longer_qualifies_trailing_precip_and_never_substitutes(self) -> None:
        courses = load_courses(COURSES_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "saved_round.json"
            saved = agent_mod.save_round(
                "torrey-pines-south",
                "2027-01-02",
                holes=9,
                start_time="10:00",
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: self._make_day(),
            )
            self.assertEqual(saved["status"], "saved")

            # Rain occurs in trailing precipitation hour 12:00 (covers 11:00-12:00);
            # 13:00-15:00 is completely dry and would qualify if re-ranked.
            fresh_day = self._make_day(overrides={12: {"precip_in": 0.05}})
            res = agent_mod.recheck_saved_round(
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: fresh_day,
            )
            self.assertEqual(res["status"], "no_longer_qualifies")
            self.assertEqual(res["exit_code"], 0)
            self.assertEqual(res["start_time"], "2027-01-02T10:00:00-08:00")
            self.assertEqual(res["end_time"], "2027-01-02T12:00:00-08:00")
            self.assertTrue(any("ending 12:00" in r for r in res["reasons"]))

            rendered = agent_mod.format_recheck_result(res)
            self.assertIn("No longer qualifies", rendered)
            self.assertIn("10:00", rendered)
            self.assertIn("12:00", rendered)
            self.assertIn("No alternative window was ranked or substituted.", rendered)
            self.assertNotIn("1:00", rendered)
            self.assertNotIn("3:00", rendered)

    def test_no_saved_round_and_inconsistent_save_skip_fetch(self) -> None:
        courses = load_courses(COURSES_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "saved_round.json"
            mock_fetch = MagicMock()

            missing = agent_mod.recheck_saved_round(
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=mock_fetch,
            )
            self.assertEqual(missing["status"], "no_saved_round")
            self.assertEqual(missing["exit_code"], 1)
            mock_fetch.assert_not_called()

            # Create a valid save then mutate redundant fields one by one.
            agent_mod.save_round(
                "torrey-pines-south",
                "2027-01-02",
                holes=9,
                finish_by="16:00",
                start_time="10:00",
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: self._make_day(),
            )
            valid_data = json.loads(save_path.read_text(encoding="utf-8"))

            mutations = [
                lambda d: d.update({"course_name": "Wrong Course Name"}),
                lambda d: d.update({"course_id": "does-not-exist"}),
                lambda d: d.update({"end_time": "2027-01-02T14:00:00-08:00"}),
                lambda d: d["preferences"].update({"round_hours": 4}),
                lambda d: d["preferences"].update({"finish_by_minutes": 900}),
                lambda d: d.update({"finish_by": None}),
            ]
            for mutate in mutations:
                bad = json.loads(json.dumps(valid_data))
                mutate(bad)
                save_path.write_text(json.dumps(bad), encoding="utf-8")
                res = agent_mod.recheck_saved_round(
                    saved_round_path=save_path,
                    catalog=courses,
                    fetch_fn=mock_fetch,
                )
                self.assertEqual(res["status"], "no_saved_round")
                self.assertEqual(res["exit_code"], 1)

            mock_fetch.assert_not_called()

    def test_forecast_unavailable_and_incomplete_return_exit_1(self) -> None:
        courses = load_courses(COURSES_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "saved_round.json"
            agent_mod.save_round(
                "torrey-pines-south",
                "2027-01-02",
                holes=9,
                start_time="10:00",
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: self._make_day(),
            )

            def fail_fetch(*args: object, **kwargs: object) -> list[dict[str, object]]:
                raise WeatherError("Open-Meteo HTTP 503")

            unavail = agent_mod.recheck_saved_round(
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=fail_fetch,
            )
            self.assertEqual(unavail["status"], "forecast_unavailable")
            self.assertEqual(unavail["exit_code"], 1)
            self.assertIn("Forecast unavailable", agent_mod.format_recheck_result(unavail))

            empty = agent_mod.recheck_saved_round(
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: [],
            )
            self.assertEqual(empty["status"], "forecast_incomplete")
            self.assertEqual(empty["exit_code"], 1)

            # Missing trailing precipitation hour 12:00.
            no_trailing = [h for h in self._make_day() if h["time"] != "2027-01-02T12:00"]
            incomplete = agent_mod.recheck_saved_round(
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: no_trailing,
            )
            self.assertEqual(incomplete["status"], "forecast_incomplete")
            self.assertEqual(incomplete["exit_code"], 1)
            self.assertIn("missing precipitation hour 2027-01-02T12:00", " ".join(incomplete["reasons"]))

    def test_cli_flags_bypass_ollama_and_failed_save_preserves_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "saved_round.json"
            stdout = StringIO()
            stderr = StringIO()

            with (
                patch.object(agent_mod, "DEFAULT_SAVED_ROUND_PATH", save_path),
                patch.object(agent_mod, "build_agent", side_effect=AssertionError("Ollama must not be called")),
                patch("agent.fetch_forecast", return_value=self._make_day()),
                redirect_stdout(stdout),
                patch("sys.stderr", stderr),
            ):
                code = agent_main(
                    [
                        "--save-round",
                        "--course",
                        "torrey-pines-south",
                        "--date",
                        "2027-01-02",
                        "--holes",
                        "9",
                        "--start-time",
                        "10:00",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("Saved qualifying round", stdout.getvalue())
            original_bytes = save_path.read_bytes()

            # Failed save (rain everywhere -> no qualifying window) must preserve existing file.
            stormy_day = self._make_day(overrides={h: {"precip_in": 0.25} for h in range(7, 19)})
            stderr_fail = StringIO()
            with (
                patch.object(agent_mod, "DEFAULT_SAVED_ROUND_PATH", save_path),
                patch.object(agent_mod, "build_agent", side_effect=AssertionError("Ollama must not be called")),
                patch("agent.fetch_forecast", return_value=stormy_day),
                patch("sys.stderr", stderr_fail),
            ):
                fail_code = agent_main(
                    [
                        "--save-round",
                        "--course",
                        "torrey-pines-south",
                        "--date",
                        "2027-01-02",
                    ]
                )
            self.assertEqual(fail_code, 1)
            self.assertEqual(save_path.read_bytes(), original_bytes)

            # --recheck must also bypass Ollama and return exit 0.
            recheck_out = StringIO()
            with (
                patch.object(agent_mod, "DEFAULT_SAVED_ROUND_PATH", save_path),
                patch.object(agent_mod, "build_agent", side_effect=AssertionError("Ollama must not be called")),
                patch("agent.fetch_forecast", return_value=self._make_day()),
                redirect_stdout(recheck_out),
            ):
                recheck_code = agent_main(["--recheck"])
            self.assertEqual(recheck_code, 0)
            self.assertIn("Still qualifies", recheck_out.getvalue())

    def test_recheck_cli_reports_incomplete_for_api_null_through_normalizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "saved_round.json"
            clean_day = normalize_open_meteo_hourly(self._make_api_payload())
            with (
                patch.object(agent_mod, "DEFAULT_SAVED_ROUND_PATH", save_path),
                patch.object(agent_mod, "build_agent", side_effect=AssertionError("Ollama must not be called")),
                patch("agent.fetch_forecast", return_value=clean_day),
                redirect_stdout(StringIO()),
            ):
                save_code = agent_main(
                    [
                        "--save-round",
                        "--course",
                        "torrey-pines-south",
                        "--date",
                        "2027-01-02",
                        "--holes",
                        "9",
                        "--start-time",
                        "10:00",
                    ]
                )
            self.assertEqual(save_code, 0)

            null_payload = self._make_api_payload(
                null_overrides={
                    10: {"wind_speed_10m": None, "precipitation_probability": None},
                    12: {"precipitation": None},
                }
            )
            normalized_nulls = normalize_open_meteo_hourly(null_payload)
            recheck_err = StringIO()
            with (
                patch.object(agent_mod, "DEFAULT_SAVED_ROUND_PATH", save_path),
                patch.object(agent_mod, "build_agent", side_effect=AssertionError("Ollama must not be called")),
                patch("agent.fetch_forecast", return_value=normalized_nulls),
                patch("sys.stderr", recheck_err),
            ):
                recheck_code = agent_main(["--recheck"])

            self.assertEqual(recheck_code, 1)
            output = recheck_err.getvalue()
            self.assertIn("Forecast incomplete", output)
            self.assertIn("missing wind_mph at 2027-01-02T10:00", output)
            self.assertIn("missing precip_prob at 2027-01-02T10:00", output)
            self.assertIn("missing precip_in at 2027-01-02T12:00", output)
            self.assertIn("no alternative window was substituted", output)

    def test_baseline_changes_threshold_crossing_order_and_immutability(self) -> None:
        courses = load_courses(COURSES_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "saved_round.json"
            base_day = self._make_day(
                overrides={
                    10: {"wind_mph": 6.0, "wind_gust_mph": 10.0, "cloud_cover_pct": 10.0, "precip_prob": 5.0},
                    11: {"wind_mph": 6.0, "wind_gust_mph": 10.0, "cloud_cover_pct": 10.0, "precip_prob": 5.0},
                }
            )
            save_res = agent_mod.save_round(
                "torrey-pines-south",
                "2027-01-02",
                holes=9,
                start_time="10:00",
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: base_day,
            )
            self.assertEqual(save_res["status"], "saved")
            saved_bytes = save_path.read_bytes()
            saved_json = json.loads(saved_bytes.decode("utf-8"))
            self.assertIn("baseline_metrics", saved_json)
            self.assertEqual(saved_json["baseline_metrics"]["avg_wind_mph"], 6.0)
            self.assertEqual(saved_json["baseline_metrics"]["max_precip_prob"], 5.0)

            # First recheck: cloud cover changes ordinarily (10% -> 25%), wind & rain prob cross max.
            crossed_day = self._make_day(
                overrides={
                    10: {"wind_mph": 16.0, "wind_gust_mph": 18.0, "cloud_cover_pct": 25.0, "precip_prob": 35.0},
                    11: {"wind_mph": 16.0, "wind_gust_mph": 18.0, "cloud_cover_pct": 25.0, "precip_prob": 35.0},
                }
            )
            res1 = agent_mod.recheck_saved_round(
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: crossed_day,
            )
            self.assertEqual(res1["status"], "no_longer_qualifies")
            self.assertTrue(res1["has_baseline"])
            changes = res1["changes"]
            self.assertGreaterEqual(len(changes), 3)
            # Threshold crossings come before ordinary changes.
            crossing_indices = [i for i, line in enumerate(changes) if "crossed max" in line]
            ordinary_indices = [i for i, line in enumerate(changes) if "crossed max" not in line]
            self.assertTrue(crossing_indices)
            self.assertTrue(ordinary_indices)
            self.assertLess(max(crossing_indices), min(ordinary_indices))
            self.assertTrue(any("Rain probability: 5% → 35% (crossed max 20%)" in line for line in changes))
            self.assertTrue(any("Avg wind: 6.0 mph → 16.0 mph (crossed max 15.0 mph)" in line for line in changes))
            self.assertEqual(save_path.read_bytes(), saved_bytes)

            # Second recheck with different weather still compares against the ORIGINAL 5% / 6.0 mph baseline.
            still_ok_day = self._make_day(
                overrides={
                    10: {"wind_mph": 8.0, "wind_gust_mph": 12.0, "cloud_cover_pct": 10.2, "precip_prob": 10.0},
                    11: {"wind_mph": 8.0, "wind_gust_mph": 12.0, "cloud_cover_pct": 10.2, "precip_prob": 10.0},
                }
            )
            res2 = agent_mod.recheck_saved_round(
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: still_ok_day,
            )
            self.assertEqual(res2["status"], "still_qualifies")
            self.assertTrue(res2["has_baseline"])
            self.assertIn("Rain probability: 5% → 10%", res2["changes"])
            self.assertIn("Avg wind: 6.0 mph → 8.0 mph", res2["changes"])
            # Cloud cover 10.0 -> 10.2 displays identically as 10% -> 10%, so it is omitted.
            self.assertFalse(any(line.startswith("Cloud cover:") for line in res2["changes"]))
            self.assertEqual(save_path.read_bytes(), saved_bytes)

    def test_exact_limit_and_just_over_limit_precision(self) -> None:
        prefs = dict(agent_mod.DEFAULT_ROUND_PREFERENCES)
        baseline = {
            "total_precip_in": 0.0,
            "max_precip_in_per_hour": 0.0,
            "max_precip_prob": 20.0,
            "avg_wind_mph": 15.0,
            "max_gust_mph": 22.0,
            "avg_cloud_cover_pct": 100.0,
        }
        # Exactly at every limit -> no crossing, no changes.
        at_limit = dict(baseline)
        self.assertEqual(agent_mod.summarize_saved_round_changes(baseline, at_limit, prefs), [])

        # Just over avg_wind_mph limit (15.00 -> 15.04): escalates precision so it does not say 15.0 -> 15.0.
        just_over = {**baseline, "avg_wind_mph": 15.04}
        changes = agent_mod.summarize_saved_round_changes(baseline, just_over, prefs)
        self.assertEqual(changes, ["Avg wind: 15 mph → 15.04 mph (crossed max 15 mph)"])

    def test_legacy_saved_round_without_baseline_and_incomplete_recheck(self) -> None:
        courses = load_courses(COURSES_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "saved_round.json"
            agent_mod.save_round(
                "torrey-pines-south",
                "2027-01-02",
                holes=9,
                start_time="10:00",
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: self._make_day(),
            )
            legacy_data = json.loads(save_path.read_text(encoding="utf-8"))
            legacy_data.pop("baseline_metrics", None)
            save_path.write_text(json.dumps(legacy_data), encoding="utf-8")

            res = agent_mod.recheck_saved_round(
                saved_round_path=save_path,
                catalog=courses,
                fetch_fn=lambda *a, **kw: self._make_day(),
            )
            self.assertEqual(res["status"], "still_qualifies")
            self.assertFalse(res["has_baseline"])
            self.assertEqual(res["changes"], [])

            # Incomplete forecast must emit no deltas even when baseline exists.
            save_with_baseline = Path(tmp) / "saved_with_baseline.json"
            agent_mod.save_round(
                "torrey-pines-south",
                "2027-01-02",
                holes=9,
                start_time="10:00",
                saved_round_path=save_with_baseline,
                catalog=courses,
                fetch_fn=lambda *a, **kw: self._make_day(),
            )
            before_bytes = save_with_baseline.read_bytes()
            missing_hour = [h for h in self._make_day() if h["time"] != "2027-01-02T12:00"]
            inc = agent_mod.recheck_saved_round(
                saved_round_path=save_with_baseline,
                catalog=courses,
                fetch_fn=lambda *a, **kw: missing_hour,
            )
            self.assertEqual(inc["status"], "forecast_incomplete")
            self.assertTrue(inc["has_baseline"])
            self.assertEqual(inc["changes"], [])
            self.assertEqual(save_with_baseline.read_bytes(), before_bytes)

    def test_format_recheck_result_renders_changes_baseline_and_omits_incomplete_unavailable(self) -> None:
        base = {
            "course": "Torrey Pines South",
            "date": "2027-01-02",
            "start_time": "2027-01-02T10:00:00-08:00",
            "end_time": "2027-01-02T12:00:00-08:00",
            "holes": 9,
            "finish_by": None,
            "metrics": {
                "max_precip_prob": 40,
                "total_precip_in": 0.0,
                "avg_wind_mph": 16.0,
                "max_gust_mph": 20.0,
                "avg_cloud_cover_pct": 25.0,
            },
            "reasons": ["Avg wind 16.0 mph > 15 mph"],
        }

        ordered_changes = [
            "Avg wind: 8.0 mph → 16.0 mph (crossed max 15 mph)",
            "Rain probability: 0% → 40%",
        ]
        changed_text = agent_mod.format_recheck_result(
            {**base, "status": "no_longer_qualifies", "has_baseline": True, "changes": ordered_changes}
        )
        self.assertIn(
            "Changes since saved: Avg wind: 8.0 mph → 16.0 mph (crossed max 15 mph); Rain probability: 0% → 40%.",
            changed_text,
        )
        self.assertLess(
            changed_text.index("Avg wind: 8.0 mph"),
            changed_text.index("Rain probability: 0%"),
        )

        no_changes_text = agent_mod.format_recheck_result(
            {**base, "status": "still_qualifies", "has_baseline": True, "changes": []}
        )
        self.assertIn("Changes since saved: none at display precision.", no_changes_text)

        legacy_text = agent_mod.format_recheck_result(
            {**base, "status": "still_qualifies", "has_baseline": False, "changes": []}
        )
        self.assertIn(
            "Changes since saved: no saved baseline; showing fresh forecast only.",
            legacy_text,
        )

        incomplete_text = agent_mod.format_recheck_result(
            {
                **base,
                "status": "forecast_incomplete",
                "has_baseline": True,
                "changes": ordered_changes,
                "reasons": ["missing 12:00 hour"],
            }
        )
        self.assertNotIn("Changes since saved:", incomplete_text)

        unavailable_text = agent_mod.format_recheck_result(
            {
                **base,
                "status": "forecast_unavailable",
                "has_baseline": True,
                "changes": ordered_changes,
                "error": "Open-Meteo HTTP 503",
            }
        )
        self.assertNotIn("Changes since saved:", unavailable_text)


if __name__ == "__main__":
    unittest.main()
