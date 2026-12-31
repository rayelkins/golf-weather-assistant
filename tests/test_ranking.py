"""Unit tests for ranking logic and fixture loading."""

from __future__ import annotations

import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

from datetime import datetime
from zoneinfo import ZoneInfo

from agent import (
    _build_system_prompt,
    _validate_local_ollama_host,
    get_golf_weather,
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


if __name__ == "__main__":
    unittest.main()
