"""Offline tests for the local FastAPI form-first web UI (Stage B)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from strands import Agent

import agent
from weather import DEFAULT_TIMEZONE, WeatherError, load_courses, normalize_open_meteo_hourly
from web import create_app


def _make_hourly(
    date: str,
    *,
    wind_mph: float = 6.0,
    gust_mph: float = 10.0,
    cloud_pct: float = 20.0,
    precip_prob: float = 0.0,
    precip_in: float = 0.0,
    overrides: dict[int, dict[str, float]] | None = None,
) -> list[dict[str, object]]:
    hours: list[dict[str, object]] = []
    for hour in range(24):
        entry: dict[str, object] = {
            "time": f"{date}T{hour:02d}:00",
            "temperature_f": 68.0,
            "wind_mph": wind_mph,
            "wind_gust_mph": gust_mph,
            "cloud_cover_pct": cloud_pct,
            "precip_prob": precip_prob,
            "precip_in": precip_in,
        }
        if overrides and hour in overrides:
            entry.update(overrides[hour])
        hours.append(entry)
    return hours


class WebAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.date = "2026-12-30"
        self.real_catalog = load_courses(agent.DEFAULT_COURSES_PATH)
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.saved_last_tool = agent._LAST_TOOL_RESULT
        self.saved_last_fav = agent._LAST_FAVORITES_RESULT
        agent._LAST_TOOL_RESULT = None
        agent._LAST_FAVORITES_RESULT = None

    def tearDown(self) -> None:
        self.tmpdir.cleanup()
        agent._LAST_TOOL_RESULT = self.saved_last_tool
        agent._LAST_FAVORITES_RESULT = self.saved_last_fav

    def _write_favorites(self, content: object) -> Path:
        path = self.tmp_path / "favorites.json"
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_text(json.dumps(content), encoding="utf-8")
        return path

    def _make_fetch(self, by_id: dict[str, list[dict[str, object]]]):
        calls: list[str] = []

        def fake_fetch(course, start_date=None, end_date=None, **_kwargs):
            calls.append(course["id"])
            data = by_id.get(course["id"])
            if data is None:
                raise WeatherError(f"Open-Meteo HTTP 503 for course '{course['id']}': unavailable")
            return data

        return fake_fetch, calls

    def test_index_serves_html_with_separate_ask_section_and_neutral_link_label(self) -> None:
        app = create_app(favorites_path=self.tmp_path / "missing.json")
        client = TestClient(app)
        resp = client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/html", resp.headers["content-type"])
        self.assertIn("Golf Weather Assistant", resp.text)
        self.assertIn('id="ask-form"', resp.text)
        self.assertIn("(experimental)", resp.text)
        self.assertIn('id="ask-status"', resp.text)
        self.assertIn('id="results-stale-note"', resp.text)
        self.assertIn("Compare my favorites tomorrow for 9 holes, finishing by 4 p.m.", resp.text)

        js_resp = client.get("/static/app.js")
        self.assertEqual(js_resp.status_code, 200)
        self.assertIn("Check tee-time availability", js_resp.text)
        self.assertIn("do not guarantee tee-time availability", js_resp.text)
        self.assertIn("/api/ask", js_resp.text)

    def test_courses_endpoint_reports_missing_empty_and_invalid_favorites_without_paths(self) -> None:
        missing_path = self.tmp_path / "favorites.json"
        client = TestClient(create_app(favorites_path=missing_path))
        resp = client.get("/api/courses")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["favorites"]["configured"])
        self.assertEqual(body["favorites"]["course_ids"], [])
        self.assertIn("No favorites configured", body["favorites"]["error"])
        self.assertNotIn(str(self.tmp_path), body["favorites"]["error"])
        self.assertGreater(len(body["courses"]), 0)

        empty_path = self._write_favorites([])
        empty_body = TestClient(create_app(favorites_path=empty_path)).get("/api/courses").json()
        self.assertFalse(empty_body["favorites"]["configured"])
        self.assertIn("empty", empty_body["favorites"]["error"])
        self.assertNotIn(str(self.tmp_path), empty_body["favorites"]["error"])

        malformed_path = self._write_favorites("{not json")
        bad_json_body = TestClient(create_app(favorites_path=malformed_path)).get("/api/courses").json()
        self.assertFalse(bad_json_body["favorites"]["configured"])
        self.assertIn("valid JSON", bad_json_body["favorites"]["error"])
        self.assertNotIn(str(self.tmp_path), bad_json_body["favorites"]["error"])

        unknown_path = self._write_favorites(["not-a-real-course-id"])
        unknown_body = TestClient(create_app(favorites_path=unknown_path)).get("/api/courses").json()
        self.assertFalse(unknown_body["favorites"]["configured"])
        self.assertIn("unknown course ID", unknown_body["favorites"]["error"])
        self.assertNotIn(str(self.tmp_path), unknown_body["favorites"]["error"])

        over_path = self._write_favorites(
            [
                "balboa-park-golf-course",
                "balboa-park-9-hole-course",
                "mission-bay-golf-course",
                "the-loma-club",
            ]
        )
        over_body = TestClient(create_app(favorites_path=over_path)).get("/api/courses").json()
        self.assertFalse(over_body["favorites"]["configured"])
        self.assertIn("more than 3", over_body["favorites"]["error"])
        self.assertNotIn(str(self.tmp_path), over_body["favorites"]["error"])

    def test_single_course_and_named_comparison_match_cli_results(self) -> None:
        forecasts = {
            "balboa-park-golf-course": _make_hourly(self.date, wind_mph=5.0, gust_mph=8.0, cloud_pct=10.0),
            "balboa-park-9-hole-course": _make_hourly(self.date, wind_mph=9.0, gust_mph=14.0, cloud_pct=40.0),
        }
        fake_fetch, calls = self._make_fetch(forecasts)
        client = TestClient(create_app(favorites_path=self.tmp_path / "missing.json", fetch_fn=fake_fetch))

        # Single course parity
        web_single = client.post(
            "/api/forecast",
            json={
                "mode": "courses",
                "courses": ["balboa-park-golf-course"],
                "date": self.date,
                "holes": 9,
                "finish_by": "4:00 PM",
            },
        )
        self.assertEqual(web_single.status_code, 200)
        ws = web_single.json()
        self.assertEqual(ws["mode"], "single")
        with patch("agent.fetch_forecast", side_effect=fake_fetch):
            cli_single = agent.get_golf_weather(
                course="balboa-park-golf-course",
                date=self.date,
                holes=9,
                finish_by="4:00 PM",
            )
        self.assertEqual(ws["course_id"], cli_single["course_id"])
        self.assertEqual(ws["status"], cli_single["status"])
        self.assertEqual(ws["windows"][0]["start_time"], cli_single["windows"][0]["start_time"])
        self.assertEqual(ws["windows"][0]["end_time"], cli_single["windows"][0]["end_time"])
        self.assertEqual(ws["windows"][0]["qualified"], cli_single["windows"][0]["qualified"])
        self.assertEqual(
            ws["booking_links"],
            agent.enrich_booking_links(cli_single, catalog=self.real_catalog),
        )

        # Named comparison parity
        web_cmp = client.post(
            "/api/forecast",
            json={
                "mode": "courses",
                "courses": ["balboa-park-9-hole-course", "balboa-park-golf-course"],
                "date": self.date,
                "holes": 9,
                "finish_by": "4:00 PM",
            },
        )
        self.assertEqual(web_cmp.status_code, 200)
        wc = web_cmp.json()
        with patch("agent.fetch_forecast", side_effect=fake_fetch):
            cli_cmp = agent.compare_golf_weather(
                courses=["balboa-park-9-hole-course", "balboa-park-golf-course"],
                date=self.date,
                holes=9,
                finish_by="4:00 PM",
            )
        self.assertEqual(wc["status"], cli_cmp["status"])
        self.assertEqual(wc["winner"], cli_cmp["winner"])
        self.assertEqual(
            [c["course_id"] for c in wc["ranked_courses"]],
            [c["course_id"] for c in cli_cmp["ranked_courses"]],
        )
        self.assertEqual(
            [(c["best_window"]["start_time"], c["best_window"]["end_time"]) for c in wc["ranked_courses"]],
            [(c["best_window"]["start_time"], c["best_window"]["end_time"]) for c in cli_cmp["ranked_courses"]],
        )
        self.assertEqual(
            wc["booking_links"],
            agent.enrich_booking_links(cli_cmp, catalog=self.real_catalog),
        )
        self.assertGreater(len(calls), 0)

    def test_balboa_ids_preserve_exact_distinct_urls_and_no_url_course_omits_link(self) -> None:
        custom_catalog = [
            *self.real_catalog,
            {
                "id": "fixture-no-url",
                "name": "Fixture No URL Club",
                "aliases": [],
                "location": "San Diego, CA",
                "latitude": 32.7,
                "longitude": -117.1,
                "timezone": "America/Los_Angeles",
                "verified": True,
            },
        ]
        catalog_path = self.tmp_path / "courses.json"
        catalog_path.write_text(json.dumps(custom_catalog), encoding="utf-8")

        forecasts = {
            "balboa-park-golf-course": _make_hourly(self.date, wind_mph=5.0, gust_mph=8.0),
            "balboa-park-9-hole-course": _make_hourly(self.date, wind_mph=6.0, gust_mph=9.0),
            "fixture-no-url": _make_hourly(self.date, wind_mph=7.0, gust_mph=10.0),
        }
        fake_fetch, _ = self._make_fetch(forecasts)
        client = TestClient(
            create_app(
                courses_path=catalog_path,
                favorites_path=self.tmp_path / "missing.json",
                fetch_fn=fake_fetch,
            )
        )

        resp = client.post(
            "/api/forecast",
            json={
                "mode": "courses",
                "courses": [
                    "balboa-park-golf-course",
                    "balboa-park-9-hole-course",
                    "fixture-no-url",
                ],
                "date": self.date,
                "holes": 9,
            },
        )
        self.assertEqual(resp.status_code, 200)
        links = {item["course_id"]: item for item in resp.json()["booking_links"]}
        self.assertEqual(
            links["balboa-park-golf-course"]["url"],
            "https://foreupsoftware.com/index.php/booking/19348/1470#/teetimes",
        )
        self.assertEqual(links["balboa-park-golf-course"]["course"], "Balboa Park Golf Course")
        self.assertEqual(
            links["balboa-park-9-hole-course"]["url"],
            "https://foreupsoftware.com/index.php/booking/19348/1470#/teetimes",
        )
        self.assertEqual(links["balboa-park-9-hole-course"]["course"], "Balboa Park 9-Hole Course")
        self.assertNotIn("fixture-no-url", links)

    def test_booking_link_with_and_without_url_never_contacts_booking_site(self) -> None:
        forecasts = {
            "torrey-pines-south": _make_hourly(self.date, wind_mph=5.0, gust_mph=8.0),
            "tecolote-canyon-golf-course": _make_hourly(self.date, wind_mph=6.0, gust_mph=9.0),
        }
        fake_fetch, calls = self._make_fetch(forecasts)
        client = TestClient(
            create_app(favorites_path=self.tmp_path / "missing.json", fetch_fn=fake_fetch)
        )

        with patch("urllib.request.urlopen", side_effect=AssertionError("must not open network")) as mock_open:
            resp = client.post(
                "/api/forecast",
                json={
                    "mode": "courses",
                    "courses": ["torrey-pines-south", "tecolote-canyon-golf-course"],
                    "date": self.date,
                    "holes": 9,
                },
            )

        self.assertEqual(resp.status_code, 200)
        mock_open.assert_not_called()
        self.assertEqual(set(calls), {"torrey-pines-south", "tecolote-canyon-golf-course"})

        body = resp.json()
        self.assertEqual(
            {c["course_id"] for c in body["ranked_courses"]},
            {"torrey-pines-south", "tecolote-canyon-golf-course"},
        )
        links = body["booking_links"]
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["course_id"], "torrey-pines-south")
        self.assertEqual(links[0]["course"], "Torrey Pines South Course")
        self.assertEqual(
            links[0]["url"],
            "https://foreupsoftware.com/index.php/booking/19347/1487#/teetimes",
        )

    def test_favorites_flow_and_missing_favorites_zero_fetches(self) -> None:
        forecasts = {
            "mission-bay-golf-course": _make_hourly(self.date, wind_mph=6.0, gust_mph=10.0),
            "the-loma-club": _make_hourly(self.date, wind_mph=4.0, gust_mph=7.0),
        }
        fake_fetch, calls = self._make_fetch(forecasts)

        missing_client = TestClient(
            create_app(favorites_path=self.tmp_path / "missing.json", fetch_fn=fake_fetch)
        )
        missing_resp = missing_client.post(
            "/api/forecast",
            json={"mode": "favorites", "date": self.date, "holes": 9},
        )
        self.assertEqual(missing_resp.status_code, 400)
        self.assertEqual(calls, [])

        fav_path = self._write_favorites(["mission-bay-golf-course", "the-loma-club"])
        fav_client = TestClient(create_app(favorites_path=fav_path, fetch_fn=fake_fetch))
        fav_resp = fav_client.post(
            "/api/forecast",
            json={"mode": "favorites", "date": self.date, "holes": 9, "finish_by": "16:00"},
        )
        self.assertEqual(fav_resp.status_code, 200)
        body = fav_resp.json()
        self.assertTrue(body["is_favorites"])
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["winner"], "The Loma Club")
        self.assertEqual(
            set(calls),
            {"mission-bay-golf-course", "the-loma-club"},
        )

    def test_fallback_fitting_cutoff_and_bad_input_and_forecast_failure(self) -> None:
        fallback_hours = _make_hourly(self.date, wind_mph=18.0, gust_mph=26.0, precip_prob=40.0)
        fake_fetch, calls = self._make_fetch({"balboa-park-9-hole-course": fallback_hours})
        client = TestClient(create_app(favorites_path=self.tmp_path / "missing.json", fetch_fn=fake_fetch))

        fb_resp = client.post(
            "/api/forecast",
            json={
                "mode": "courses",
                "courses": ["balboa-park-9-hole-course"],
                "date": self.date,
                "holes": 9,
                "finish_by": "16:00",
            },
        )
        self.assertEqual(fb_resp.status_code, 200)
        fb = fb_resp.json()
        self.assertEqual(fb["status"], "fallback")
        self.assertFalse(fb["fallback"]["window"]["qualified"])
        self.assertLessEqual(fb["fallback"]["window"]["end_time"], f"{self.date}T16:00:00-08:00")
        self.assertTrue(fb["booking_links"][0]["is_fallback"])

        # Bad inputs trigger zero new fetches
        before_bad = len(calls)
        for bad_payload in (
            {"mode": "courses", "courses": [], "date": self.date, "holes": 9},
            {"mode": "courses", "courses": ["balboa-park-9-hole-course"], "date": "next Friday", "holes": 9},
            {"mode": "courses", "courses": ["balboa-park-9-hole-course"], "date": self.date, "holes": 12},
            {"mode": "courses", "courses": ["balboa-park-9-hole-course"], "date": self.date, "holes": 9, "finish_by": "before dark"},
            {"mode": "courses", "courses": ["https://example.com"], "date": self.date, "holes": 9},
        ):
            r = client.post("/api/forecast", json=bad_payload)
            self.assertEqual(r.status_code, 400, msg=str(bad_payload))
        self.assertEqual(len(calls), before_bad)

        # Forecast failure returns clean 502 with no trace
        fail_resp = client.post(
            "/api/forecast",
            json={"mode": "courses", "courses": ["mission-bay-golf-course"], "date": self.date, "holes": 9},
        )
        self.assertEqual(fail_resp.status_code, 502)
        self.assertIn("Unable to fetch forecast data", fail_resp.json()["error"])
        self.assertNotIn("Traceback", fail_resp.text)

    def test_independent_requests_do_not_leak_state_or_mutate_cli_globals(self) -> None:
        forecasts = {
            "balboa-park-golf-course": _make_hourly(self.date, wind_mph=5.0, gust_mph=8.0),
            "mission-bay-golf-course": _make_hourly(self.date, wind_mph=6.0, gust_mph=9.0),
        }
        fake_fetch, _ = self._make_fetch(forecasts)
        client = TestClient(create_app(favorites_path=self.tmp_path / "missing.json", fetch_fn=fake_fetch))

        r1 = client.post(
            "/api/forecast",
            json={"mode": "courses", "courses": ["balboa-park-golf-course"], "date": self.date, "holes": 9},
        ).json()
        r2 = client.post(
            "/api/forecast",
            json={"mode": "courses", "courses": ["mission-bay-golf-course"], "date": self.date, "holes": 9},
        ).json()

        self.assertEqual(r1["course_id"], "balboa-park-golf-course")
        self.assertEqual(r2["course_id"], "mission-bay-golf-course")
        self.assertEqual([b["course_id"] for b in r1["booking_links"]], ["balboa-park-golf-course"])
        self.assertEqual([b["course_id"] for b in r2["booking_links"]], ["mission-bay-golf-course"])
        self.assertIsNone(agent._LAST_TOOL_RESULT)
        self.assertIsNone(agent._LAST_FAVORITES_RESULT)


class _StubStreamingModel:
    """Minimal Strands-compatible streaming model for testing real @tool capture."""

    stateful = False

    def __init__(
        self,
        tool_call: tuple[str, dict[str, object], str] | None,
        *,
        final_text: str = "Done.",
        raise_exc: Exception | None = None,
    ) -> None:
        self.tool_call = tool_call
        self.final_text = final_text
        self.raise_exc = raise_exc
        self.turn = 0
        self.config: dict[str, object] = {}

    def get_config(self) -> dict[str, object]:
        return self.config

    def update_config(self, **kwargs: object) -> None:
        self.config.update(kwargs)

    async def stream(
        self,
        messages: object,
        tool_specs: object = None,
        system_prompt: object = None,
        *,
        tool_choice: object = None,
        **kwargs: object,
    ):
        if self.raise_exc is not None:
            raise self.raise_exc
        self.turn += 1
        if self.turn == 1 and self.tool_call is not None:
            name, tool_input, tool_id = self.tool_call
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": tool_id, "name": name}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_input)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": self.final_text}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}


class RequestScopedCaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.date = "2026-12-30"
        self.saved_last_tool = agent._LAST_TOOL_RESULT
        self.saved_last_fav = agent._LAST_FAVORITES_RESULT
        agent._LAST_TOOL_RESULT = None
        agent._LAST_FAVORITES_RESULT = None

    def tearDown(self) -> None:
        agent._LAST_TOOL_RESULT = self.saved_last_tool
        agent._LAST_FAVORITES_RESULT = self.saved_last_fav

    def _make_real_agent(
        self,
        tool_call: tuple[str, dict[str, object], str] | None,
        *,
        final_text: str = "Done.",
        raise_exc: Exception | None = None,
    ) -> Agent:
        return Agent(
            model=_StubStreamingModel(tool_call, final_text=final_text, raise_exc=raise_exc),
            tools=[agent.get_golf_weather, agent.compare_golf_weather],
            callback_handler=None,
        )

    def test_independent_requests_failure_then_success_and_no_tool_call(self) -> None:
        forecasts = {
            "balboa-park-golf-course": _make_hourly(self.date, wind_mph=5.0, gust_mph=8.0),
            "mission-bay-golf-course": _make_hourly(self.date, wind_mph=6.0, gust_mph=9.0),
        }

        def fake_fetch(course, start_date=None, end_date=None, **_kwargs):
            cid = course["id"]
            if cid not in forecasts:
                raise WeatherError(f"Open-Meteo HTTP 503 for course '{cid}': down")
            return forecasts[cid]

        with patch("agent.fetch_forecast", side_effect=fake_fetch):
            # Request 1: Balboa Park Golf Course
            with patch(
                "agent.build_agent",
                return_value=self._make_real_agent(
                    ("get_golf_weather", {"course": "balboa-park-golf-course", "date": self.date, "holes": 9}, "t1")
                ),
            ):
                r1 = agent.run_agent_request("Check Balboa 18")

            # Request 2: Mission Bay Golf Course
            with patch(
                "agent.build_agent",
                return_value=self._make_real_agent(
                    ("get_golf_weather", {"course": "mission-bay-golf-course", "date": self.date, "holes": 9}, "t2")
                ),
            ):
                r2 = agent.run_agent_request("Check Mission Bay")

            # Request 3: tool failure (WeatherError) followed by Request 4: success
            with patch(
                "agent.build_agent",
                return_value=self._make_real_agent(
                    ("get_golf_weather", {"course": "the-loma-club", "date": self.date, "holes": 9}, "t3"),
                    final_text="Forecast unavailable.",
                ),
            ):
                r3 = agent.run_agent_request("Check Loma")

            with patch(
                "agent.build_agent",
                return_value=self._make_real_agent(
                    ("get_golf_weather", {"course": "balboa-park-golf-course", "date": self.date, "holes": 9}, "t4")
                ),
            ):
                r4 = agent.run_agent_request("Check Balboa 18 again")

            # Request 5: model never calls a tool
            with patch(
                "agent.build_agent",
                return_value=self._make_real_agent(None, final_text="Which course would you like?"),
            ):
                r5 = agent.run_agent_request("When should I play?")

        self.assertEqual(r1["last_tool_result"]["course_id"], "balboa-park-golf-course")
        self.assertEqual(r2["last_tool_result"]["course_id"], "mission-bay-golf-course")
        self.assertIsNone(r3["last_tool_result"])
        self.assertEqual(r4["last_tool_result"]["course_id"], "balboa-park-golf-course")
        self.assertIsNone(r5["last_tool_result"])
        self.assertEqual(r5["response_text"], "Which course would you like?")
        self.assertIsNone(agent._LAST_TOOL_RESULT)
        self.assertIsNone(agent._LAST_FAVORITES_RESULT)
        self.assertIsNone(agent._CAPTURE_CTX.get())

    def test_overlapping_concurrent_requests_stay_isolated_and_reset_on_error(self) -> None:
        barrier = threading.Barrier(2, timeout=5.0)
        results: dict[str, dict[str, object]] = {}
        errors: list[Exception] = []

        def fake_fetch(course, start_date=None, end_date=None, **_kwargs):
            barrier.wait()
            return _make_hourly(self.date, wind_mph=5.0, gust_mph=8.0)

        def worker(key: str, course_id: str) -> None:
            try:
                stub = self._make_real_agent(
                    ("get_golf_weather", {"course": course_id, "date": self.date, "holes": 9}, f"t-{key}")
                )
                with patch("agent.build_agent", return_value=stub):
                    results[key] = agent.run_agent_request(f"Check {course_id}")
            except Exception as exc:  # pragma: no cover - surfaced by assertEqual below
                errors.append(exc)

        with patch("agent.fetch_forecast", side_effect=fake_fetch):
            t1 = threading.Thread(target=worker, args=("a", "balboa-park-golf-course"))
            t2 = threading.Thread(target=worker, args=("b", "balboa-park-9-hole-course"))
            t1.start()
            t2.start()
            t1.join(timeout=10.0)
            t2.join(timeout=10.0)

        self.assertEqual(errors, [])
        self.assertEqual(results["a"]["last_tool_result"]["course_id"], "balboa-park-golf-course")
        self.assertEqual(results["b"]["last_tool_result"]["course_id"], "balboa-park-9-hole-course")
        self.assertEqual(
            agent.enrich_booking_links(results["a"]["last_tool_result"])[0]["course_id"],
            "balboa-park-golf-course",
        )
        self.assertEqual(
            agent.enrich_booking_links(results["b"]["last_tool_result"])[0]["course_id"],
            "balboa-park-9-hole-course",
        )
        self.assertIsNone(agent._LAST_TOOL_RESULT)
        self.assertIsNone(agent._LAST_FAVORITES_RESULT)

        # Verify ContextVar resets even when model raises
        raising_agent = self._make_real_agent(None, raise_exc=RuntimeError("boom"))
        with patch("agent.build_agent", return_value=raising_agent):
            with self.assertRaises(RuntimeError):
                agent.run_agent_request("Will fail")
        self.assertIsNone(agent._CAPTURE_CTX.get())
        self.assertIsNone(agent._LAST_TOOL_RESULT)
        self.assertIsNone(agent._LAST_FAVORITES_RESULT)


class AskEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.date = "2026-12-30"
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.forecasts = {
            "balboa-park-golf-course": _make_hourly(self.date, wind_mph=5.0, gust_mph=8.0),
            "mission-bay-golf-course": _make_hourly(self.date, wind_mph=7.0, gust_mph=11.0),
        }

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _fake_fetch(self, course, start_date=None, end_date=None, **_kwargs):
        return self.forecasts[course["id"]]

    def test_empty_prompt_and_server_controlled_ollama_config(self) -> None:
        seen_kwargs: dict[str, object] = {}

        def fake_ask(prompt, *, model_id=None, host=None):
            seen_kwargs["prompt"] = prompt
            seen_kwargs["model_id"] = model_id
            seen_kwargs["host"] = host
            return {
                "response_text": "No tool needed https://evil.example/book",
                "last_tool_result": None,
                "last_favorites_result": None,
            }

        client = TestClient(
            create_app(
                favorites_path=self.tmp_path / "missing.json",
                fetch_fn=self._fake_fetch,
                ask_fn=fake_ask,
                ollama_host="http://127.0.0.1:11434",
                ollama_model="qwen3:4b",
            )
        )

        self.assertEqual(client.post("/api/ask", json={"prompt": "   "}).status_code, 400)
        self.assertEqual(client.post("/api/ask", json={"prompt": "a" * 501}).status_code, 400)

        # Caller-supplied host/model must be ignored; model-written URL must never become a booking link.
        resp = client.post(
            "/api/ask",
            json={
                "prompt": "Which course?",
                "host": "https://attacker.example",
                "model": "evil-model",
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["mode"], "ask_reply")
        self.assertEqual(body["status"], "no_tool_result")
        self.assertEqual(body["booking_links"], [])
        self.assertEqual(seen_kwargs["host"], "http://127.0.0.1:11434")
        self.assertEqual(seen_kwargs["model_id"], "qwen3:4b")

    def test_ask_returns_structured_scorecard_with_verified_booking_links(self) -> None:
        captured, _ = agent.run_single_course_forecast(
            course="balboa-park-golf-course",
            date=self.date,
            holes=9,
            finish_by="4:00 PM",
            fetch_fn=self._fake_fetch,
        )

        def fake_ask(prompt, *, model_id=None, host=None):
            return {
                "response_text": "Play Balboa Park Golf Course. Book at https://evil.example/fake",
                "last_tool_result": captured,
                "last_favorites_result": None,
            }

        client = TestClient(
            create_app(
                favorites_path=self.tmp_path / "missing.json",
                fetch_fn=self._fake_fetch,
                ask_fn=fake_ask,
            )
        )
        resp = client.post("/api/ask", json={"prompt": "Check Balboa Park 18 for 9 holes"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["mode"], "single")
        self.assertEqual(body["course_id"], "balboa-park-golf-course")
        self.assertEqual(len(body["booking_links"]), 1)
        self.assertEqual(
            body["booking_links"][0]["url"],
            "https://foreupsoftware.com/index.php/booking/19348/1470#/teetimes",
        )

    def test_ollama_unavailable_timeout_and_form_still_works(self) -> None:
        def unavailable_ask(prompt, *, model_id=None, host=None):
            raise ConnectionError("Connection refused: http://127.0.0.1:11434")

        client = TestClient(
            create_app(
                favorites_path=self.tmp_path / "missing.json",
                fetch_fn=self._fake_fetch,
                ask_fn=unavailable_ask,
            )
        )
        ask_resp = client.post("/api/ask", json={"prompt": "Check Balboa Park 18"})
        self.assertEqual(ask_resp.status_code, 503)
        self.assertIn("without Ollama", ask_resp.json()["error"])
        self.assertNotIn("Traceback", ask_resp.text)

        # Structured forecast form still works when Ollama is unavailable.
        form_resp = client.post(
            "/api/forecast",
            json={"mode": "courses", "courses": ["balboa-park-golf-course"], "date": self.date, "holes": 9},
        )
        self.assertEqual(form_resp.status_code, 200)
        self.assertEqual(form_resp.json()["course_id"], "balboa-park-golf-course")

        # Bounded timeout returns 504 promptly.
        def slow_ask(prompt, *, model_id=None, host=None):
            time.sleep(0.5)
            return {"response_text": "late", "last_tool_result": None, "last_favorites_result": None}

        timeout_client = TestClient(
            create_app(
                favorites_path=self.tmp_path / "missing.json",
                fetch_fn=self._fake_fetch,
                ask_fn=slow_ask,
                ask_timeout_seconds=0.05,
            )
        )
        timeout_resp = timeout_client.post("/api/ask", json={"prompt": "Slow question"})
        self.assertEqual(timeout_resp.status_code, 504)
        self.assertIn("timed out", timeout_resp.json()["error"])

    def test_ask_tool_forecast_failure_is_sanitized(self) -> None:
        def error_ask(prompt, *, model_id=None, host=None):
            return {
                "response_text": "Sorry.",
                "last_tool_result": {"error": "Open-Meteo HTTP 503 for course 'balboa-park-golf-course': down"},
                "last_favorites_result": None,
            }

        client = TestClient(
            create_app(
                favorites_path=self.tmp_path / "missing.json",
                fetch_fn=self._fake_fetch,
                ask_fn=error_ask,
            )
        )
        resp = client.post("/api/ask", json={"prompt": "Check Balboa"})
        self.assertEqual(resp.status_code, 502)
        self.assertIn("Unable to fetch forecast data", resp.json()["error"])
        self.assertNotIn("Traceback", resp.text)

    def test_single_flight_ask_guard_holds_until_worker_exits_and_releases_on_error(self) -> None:
        started = threading.Event()
        release = threading.Event()
        exited = threading.Event()
        call_count = 0
        count_lock = threading.Lock()
        mode = {"value": "block"}

        def guarded_ask(prompt, *, model_id=None, host=None):
            nonlocal call_count
            with count_lock:
                call_count += 1
            if mode["value"] == "block":
                started.set()
                release.wait(timeout=5.0)
                exited.set()
                return {
                    "response_text": "Finished late.",
                    "last_tool_result": None,
                    "last_favorites_result": None,
                }
            if mode["value"] == "error":
                raise RuntimeError("transient worker failure")
            return {
                "response_text": "Recovered cleanly.",
                "last_tool_result": None,
                "last_favorites_result": None,
            }

        client = TestClient(
            create_app(
                favorites_path=self.tmp_path / "missing.json",
                fetch_fn=self._fake_fetch,
                ask_fn=guarded_ask,
                ask_timeout_seconds=0.05,
            )
        )

        # 1. First Ask times out with 504 while worker is still blocked.
        r1 = client.post("/api/ask", json={"prompt": "First slow request"})
        self.assertEqual(r1.status_code, 504)
        self.assertTrue(started.is_set())
        self.assertFalse(exited.is_set())

        # 2. Retry while worker is still running is rejected immediately without starting a second worker.
        r2 = client.post("/api/ask", json={"prompt": "Overlapping retry"})
        self.assertEqual(r2.status_code, 409)
        self.assertEqual(
            r2.json()["error"],
            "The previous request is still running. Wait a moment, or use Check weather.",
        )
        self.assertEqual(call_count, 1)

        # 3. Check weather (structured forecast form) stays independent while Ask is busy.
        form_resp = client.post(
            "/api/forecast",
            json={"mode": "courses", "courses": ["balboa-park-golf-course"], "date": self.date, "holes": 9},
        )
        self.assertEqual(form_resp.status_code, 200)
        self.assertEqual(form_resp.json()["course_id"], "balboa-park-golf-course")

        # 4. Release the blocked worker and confirm a new Ask can succeed once it exits.
        mode["value"] = "ok"
        release.set()
        self.assertTrue(exited.wait(timeout=5.0))
        r3 = client.post("/api/ask", json={"prompt": "After exit"})
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(r3.json()["message"], "Recovered cleanly.")
        self.assertEqual(call_count, 2)

        # 5. Worker error releases the guard so a subsequent Ask succeeds.
        mode["value"] = "error"
        r4 = client.post("/api/ask", json={"prompt": "Trigger error"})
        self.assertEqual(r4.status_code, 502)
        mode["value"] = "ok"
        r5 = client.post("/api/ask", json={"prompt": "After error"})
        self.assertEqual(r5.status_code, 200)
        self.assertEqual(r5.json()["message"], "Recovered cleanly.")
        self.assertEqual(call_count, 4)


class SavedRoundEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.date = "2027-01-02"
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.saved_round_path = self.tmp_path / "saved_round.json"
        self.favorites_path = self.tmp_path / "favorites.json"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _make_client(self, fetch_fn) -> TestClient:
        app = create_app(
            courses_path=agent.DEFAULT_COURSES_PATH,
            favorites_path=self.favorites_path,
            saved_round_path=self.saved_round_path,
            fetch_fn=fetch_fn,
        )
        return TestClient(app)

    def _make_api_payload(self, null_overrides: dict[int, dict[str, object]] | None = None) -> dict[str, object]:
        hours = range(7, 19)
        null_overrides = null_overrides or {}
        return {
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
                "time": [f"{self.date}T{h:02d}:00" for h in hours],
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

    def test_index_contains_separate_saved_round_panel(self) -> None:
        client = self._make_client(lambda *a, **kw: _make_hourly(self.date))
        resp = client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.text
        self.assertIn('id="saved-round-panel"', html)
        self.assertIn('id="saved-round-feedback"', html)
        self.assertIn('id="results-content"', html)
        # Ensure saved-round-panel sits outside results-content and ask-form.
        self.assertLess(html.index('id="saved-round-panel"'), html.index('id="results-panel"'))

    def test_get_saved_round_missing_valid_and_corrupted_without_path_leak(self) -> None:
        client = self._make_client(lambda *a, **kw: _make_hourly(self.date))

        missing = client.get("/api/saved-round")
        self.assertEqual(missing.status_code, 200)
        self.assertEqual(missing.json(), {"saved": False, "round": None, "error": None})

        # Corrupted JSON must not leak the temp filesystem path.
        self.saved_round_path.write_text("{bad json", encoding="utf-8")
        corrupt = client.get("/api/saved-round")
        self.assertEqual(corrupt.status_code, 200)
        body = corrupt.json()
        self.assertFalse(body["saved"])
        self.assertIsNone(body["round"])
        self.assertIsNotNone(body["error"])
        self.assertNotIn(str(self.tmp_path), body["error"])

        # Recheck on invalid file returns 400 and skips fetch.
        calls: list[str] = []
        client_spy = self._make_client(lambda *a, **kw: (calls.append("fetch"), _make_hourly(self.date))[1])
        recheck_bad = client_spy.post("/api/saved-round/recheck")
        self.assertEqual(recheck_bad.status_code, 400)
        self.assertNotIn(str(self.tmp_path), recheck_bad.json()["error"])
        self.assertEqual(calls, [])

    def test_post_saved_round_strict_schema_and_canonical_course_id(self) -> None:
        client = self._make_client(lambda *a, **kw: _make_hourly(self.date))

        # Missing required fields (holes / start_time) rejected with 422.
        r_missing_holes = client.post(
            "/api/saved-round",
            json={"course_id": "torrey-pines-south", "date": self.date, "start_time": "10:00"},
        )
        self.assertEqual(r_missing_holes.status_code, 422)

        r_missing_start = client.post(
            "/api/saved-round",
            json={"course_id": "torrey-pines-south", "date": self.date, "holes": 9},
        )
        self.assertEqual(r_missing_start.status_code, 422)

        # Unexpected browser-supplied weather fields rejected with 422.
        for extra_field, extra_val in [
            ("metrics", {"total_precip_in": 0.0}),
            ("qualified", True),
            ("end_time", f"{self.date}T12:00:00-08:00"),
            ("preferences", {"max_wind_mph": 50.0}),
        ]:
            r_extra = client.post(
                "/api/saved-round",
                json={
                    "course_id": "torrey-pines-south",
                    "date": self.date,
                    "holes": 9,
                    "start_time": "10:00",
                    extra_field: extra_val,
                },
            )
            self.assertEqual(r_extra.status_code, 422, f"Expected 422 for extra field {extra_field}")

        # Display name / alias rejected because canonical course_id is required.
        r_alias = client.post(
            "/api/saved-round",
            json={
                "course_id": "Torrey Pines South",
                "date": self.date,
                "holes": 9,
                "start_time": "10:00",
            },
        )
        self.assertEqual(r_alias.status_code, 400)

        # Valid save succeeds and GET returns it.
        r_ok = client.post(
            "/api/saved-round",
            json={
                "course_id": "torrey-pines-south",
                "date": self.date,
                "holes": 9,
                "start_time": "10:00",
                "finish_by": "16:00",
            },
        )
        self.assertEqual(r_ok.status_code, 200)
        saved_body = r_ok.json()
        self.assertTrue(saved_body["saved"])
        self.assertEqual(saved_body["round"]["course_id"], "torrey-pines-south")
        self.assertEqual(saved_body["round"]["start_time"], f"{self.date}T10:00:00-08:00")
        self.assertEqual(saved_body["round"]["end_time"], f"{self.date}T12:00:00-08:00")
        self.assertEqual(saved_body["round"]["finish_by"], "16:00")

        r_get = client.get("/api/saved-round")
        self.assertEqual(r_get.status_code, 200)
        self.assertTrue(r_get.json()["saved"])
        self.assertEqual(r_get.json()["round"]["start_time"], f"{self.date}T10:00:00-08:00")

    def test_failed_replacement_preserves_previous_saved_round_on_disk(self) -> None:
        # Initial save succeeds for 10:00-12:00.
        client_ok = self._make_client(lambda *a, **kw: _make_hourly(self.date))
        r1 = client_ok.post(
            "/api/saved-round",
            json={
                "course_id": "torrey-pines-south",
                "date": self.date,
                "holes": 9,
                "start_time": "10:00",
            },
        )
        self.assertEqual(r1.status_code, 200)
        original_bytes = self.saved_round_path.read_bytes()

        # Attempt to replace with Balboa 10:00-12:00 where rain hits trailing hour 12:00,
        # while 13:00-15:00 is completely dry and still qualifies.
        changed_day = _make_hourly(self.date, overrides={12: {"precip_in": 0.12}})
        client_changed = self._make_client(lambda *a, **kw: changed_day)
        r_replace = client_changed.post(
            "/api/saved-round",
            json={
                "course_id": "balboa-park-golf-course",
                "date": self.date,
                "holes": 9,
                "start_time": "10:00",
            },
        )
        self.assertEqual(r_replace.status_code, 400)
        self.assertIn("does not qualify", r_replace.json()["error"])
        # Exact previous saved round must remain intact on disk.
        self.assertEqual(self.saved_round_path.read_bytes(), original_bytes)

    def test_recheck_outcomes_including_null_incomplete_and_missing(self) -> None:
        # 1. Missing file returns 404 with zero fetches.
        fetch_calls: list[str] = []
        client_missing = self._make_client(
            lambda *a, **kw: (fetch_calls.append("fetch"), _make_hourly(self.date))[1]
        )
        r_missing = client_missing.post("/api/saved-round/recheck")
        self.assertEqual(r_missing.status_code, 404)
        self.assertEqual(fetch_calls, [])

        # Save 10:00-12:00 (9 holes).
        client_save = self._make_client(lambda *a, **kw: _make_hourly(self.date))
        self.assertEqual(
            client_save.post(
                "/api/saved-round",
                json={
                    "course_id": "torrey-pines-south",
                    "date": self.date,
                    "holes": 9,
                    "start_time": "10:00",
                },
            ).status_code,
            200,
        )

        # 2. Still qualifies.
        r_ok = client_save.post("/api/saved-round/recheck")
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.json()["status"], "still_qualifies")

        # 3. No longer qualifies (trailing precip hour 12:00) without substituting 13:00-15:00.
        client_rain = self._make_client(
            lambda *a, **kw: _make_hourly(self.date, overrides={12: {"precip_in": 0.05}})
        )
        r_fail = client_rain.post("/api/saved-round/recheck")
        self.assertEqual(r_fail.status_code, 200)
        fail_body = r_fail.json()
        self.assertEqual(fail_body["status"], "no_longer_qualifies")
        self.assertEqual(fail_body["start_time"], f"{self.date}T10:00:00-08:00")
        self.assertEqual(fail_body["end_time"], f"{self.date}T12:00:00-08:00")
        self.assertTrue(any("ending 12:00" in reason for reason in fail_body["reasons"]))

        # 4. Forecast unavailable (WeatherError) returns sanitized 502.
        def fail_fetch(*a, **kw):
            raise WeatherError("Open-Meteo HTTP 503 internal detail")

        client_unavail = self._make_client(fail_fetch)
        r_unavail = client_unavail.post("/api/saved-round/recheck")
        self.assertEqual(r_unavail.status_code, 502)
        self.assertEqual(r_unavail.json()["status"], "forecast_unavailable")
        self.assertNotIn("503", r_unavail.json()["error"])

        # 5. Forecast incomplete from API null passed through real normalizer.
        null_normalized = normalize_open_meteo_hourly(
            self._make_api_payload(
                null_overrides={
                    10: {"wind_speed_10m": None, "precipitation_probability": None},
                    12: {"precipitation": None},
                }
            )
        )
        client_null = self._make_client(lambda *a, **kw: null_normalized)
        r_inc = client_null.post("/api/saved-round/recheck")
        self.assertEqual(r_inc.status_code, 200)
        inc_body = r_inc.json()
        self.assertEqual(inc_body["status"], "forecast_incomplete")
        joined = " ".join(inc_body["reasons"])
        self.assertIn("missing wind_mph at 2027-01-02T10:00", joined)
        self.assertIn("missing precip_prob at 2027-01-02T10:00", joined)
        self.assertIn("missing precip_in at 2027-01-02T12:00", joined)

    def test_overlapping_save_and_recheck_return_409(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        def blocking_fetch(*a, **kw):
            entered.set()
            release.wait(timeout=5.0)
            return _make_hourly(self.date)

        client = self._make_client(blocking_fetch)
        results: list[int] = []

        def run_first_save() -> None:
            resp = client.post(
                "/api/saved-round",
                json={
                    "course_id": "torrey-pines-south",
                    "date": self.date,
                    "holes": 9,
                    "start_time": "10:00",
                },
            )
            results.append(resp.status_code)

        t = threading.Thread(target=run_first_save)
        t.start()
        self.assertTrue(entered.wait(timeout=5.0))

        try:
            overlap_recheck = client.post("/api/saved-round/recheck")
            self.assertEqual(overlap_recheck.status_code, 409)
            overlap_save = client.post(
                "/api/saved-round",
                json={
                    "course_id": "balboa-park-golf-course",
                    "date": self.date,
                    "holes": 9,
                    "start_time": "10:00",
                },
            )
            self.assertEqual(overlap_save.status_code, 409)
            overlap_clear = client.delete("/api/saved-round")
            self.assertEqual(overlap_clear.status_code, 409)
        finally:
            release.set()
            t.join(timeout=5.0)

        self.assertEqual(results, [200])

    def test_delete_saved_round_missing_valid_corrupted_and_oserror(self) -> None:
        fetch_calls: list[str] = []
        client = self._make_client(
            lambda *a, **kw: (fetch_calls.append("fetch"), _make_hourly(self.date))[1]
        )

        # Missing file is idempotent and performs no fetch.
        r_missing = client.delete("/api/saved-round")
        self.assertEqual(r_missing.status_code, 200)
        self.assertEqual(
            r_missing.json(),
            {"saved": False, "round": None, "error": None, "cleared": False},
        )
        self.assertEqual(fetch_calls, [])

        # Save a valid round, then clear it without fetching.
        r_save = client.post(
            "/api/saved-round",
            json={
                "course_id": "torrey-pines-south",
                "date": self.date,
                "holes": 9,
                "start_time": "10:00",
            },
        )
        self.assertEqual(r_save.status_code, 200)
        self.assertTrue(self.saved_round_path.exists())
        fetch_calls.clear()

        r_clear = client.delete("/api/saved-round")
        self.assertEqual(r_clear.status_code, 200)
        self.assertEqual(
            r_clear.json(),
            {"saved": False, "round": None, "error": None, "cleared": True},
        )
        self.assertFalse(self.saved_round_path.exists())
        self.assertEqual(fetch_calls, [])

        r_get = client.get("/api/saved-round")
        self.assertEqual(r_get.status_code, 200)
        self.assertEqual(r_get.json(), {"saved": False, "round": None, "error": None})

        # Corrupted file can also be cleared.
        self.saved_round_path.write_text("{broken json", encoding="utf-8")
        r_clear_corrupt = client.delete("/api/saved-round")
        self.assertEqual(r_clear_corrupt.status_code, 200)
        self.assertTrue(r_clear_corrupt.json()["cleared"])
        self.assertFalse(self.saved_round_path.exists())

        # OSError returns 500 without leaking local paths.
        self.saved_round_path.write_text("{}", encoding="utf-8")
        with patch.object(Path, "unlink", side_effect=PermissionError(f"denied {self.tmp_path}")):
            r_err = client.delete("/api/saved-round")
        self.assertEqual(r_err.status_code, 500)
        self.assertNotIn(str(self.tmp_path), r_err.json()["error"])
        self.assertTrue(self.saved_round_path.exists())

    def test_app_js_wires_clear_saved_round_button(self) -> None:
        client = self._make_client(lambda *a, **kw: _make_hourly(self.date))
        js = client.get("/static/app.js").text
        self.assertIn("clear-saved-btn", js)
        self.assertIn("Clear saved round", js)
        self.assertIn("onClearSavedRound", js)
        self.assertIn('fetch("/api/saved-round", { method: "DELETE" })', js)
        self.assertIn("Clear your saved round?", js)
        self.assertIn("canClearSavedRoundFile", js)
        self.assertIn("Clear your unreadable saved round?", js)
        self.assertNotIn("window.confirm", js)

    def _write_fixed_catalog(self) -> Path:
        catalog_path = self.tmp_path / "courses.json"
        base = {
            "location": "San Diego, CA",
            "latitude": 32.7157,
            "longitude": -117.1611,
            "timezone": DEFAULT_TIMEZONE,
            "verified": True,
            "aliases": [],
        }
        courses = [
            {
                **base,
                "id": "course-a",
                "name": "Course Alpha",
                "booking_url": "https://a.example.test/tee-times",
            },
            {
                **base,
                "id": "course-b",
                "name": "Course Beta",
                "booking_url": "https://b.example.test/tee-times",
            },
            {
                **base,
                "id": "course-missing",
                "name": "Course Missing URL",
            },
            {
                **base,
                "id": "course-invalid-http",
                "name": "Course HTTP URL",
                "booking_url": "http://insecure.example.test/tee-times",
            },
            {
                **base,
                "id": "course-invalid-creds",
                "name": "Course Credentialed URL",
                "booking_url": "https://user:pass@creds.example.test/tee-times",
            },
        ]
        catalog_path.write_text(json.dumps(courses), encoding="utf-8")
        return catalog_path

    def test_saved_round_booking_url_follows_saved_course_not_scorecard(self) -> None:
        catalog_path = self._write_fixed_catalog()
        app = create_app(
            courses_path=catalog_path,
            favorites_path=self.favorites_path,
            saved_round_path=self.saved_round_path,
            fetch_fn=lambda *a, **kw: _make_hourly(self.date),
        )
        client = TestClient(app)

        save_resp = client.post(
            "/api/saved-round",
            json={
                "course_id": "course-a",
                "date": self.date,
                "holes": 9,
                "start_time": "10:00",
            },
        )
        self.assertEqual(save_resp.status_code, 200)
        self.assertEqual(
            save_resp.json()["round"]["booking_url"],
            "https://a.example.test/tee-times",
        )

        # Persisted saved_round.json must not include booking_url.
        on_disk = json.loads(self.saved_round_path.read_text(encoding="utf-8"))
        self.assertNotIn("booking_url", on_disk)

        # Scorecard showing course B returns B's link without changing saved course A's link.
        forecast_resp = client.post(
            "/api/forecast",
            json={
                "mode": "courses",
                "courses": ["course-b"],
                "date": self.date,
                "holes": 9,
            },
        )
        self.assertEqual(forecast_resp.status_code, 200)
        self.assertEqual(
            forecast_resp.json()["booking_links"],
            [
                {
                    "course_id": "course-b",
                    "course": "Course Beta",
                    "url": "https://b.example.test/tee-times",
                    "is_fallback": False,
                }
            ],
        )

        get_resp = client.get("/api/saved-round")
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(get_resp.json()["round"]["course_id"], "course-a")
        self.assertEqual(
            get_resp.json()["round"]["booking_url"],
            "https://a.example.test/tee-times",
        )

    def test_saved_round_omits_missing_and_invalid_booking_urls(self) -> None:
        catalog_path = self._write_fixed_catalog()
        app = create_app(
            courses_path=catalog_path,
            favorites_path=self.favorites_path,
            saved_round_path=self.saved_round_path,
            fetch_fn=lambda *a, **kw: _make_hourly(self.date),
        )
        client = TestClient(app)

        for course_id in ("course-missing", "course-invalid-http", "course-invalid-creds"):
            with self.subTest(course_id=course_id):
                save_resp = client.post(
                    "/api/saved-round",
                    json={
                        "course_id": course_id,
                        "date": self.date,
                        "holes": 9,
                        "start_time": "10:00",
                    },
                )
                self.assertEqual(save_resp.status_code, 200)
                self.assertIsNone(save_resp.json()["round"]["booking_url"])

                on_disk = json.loads(self.saved_round_path.read_text(encoding="utf-8"))
                self.assertNotIn("booking_url", on_disk)

                # Showing a course with a valid booking URL must not leak it onto the saved round.
                forecast_resp = client.post(
                    "/api/forecast",
                    json={
                        "mode": "courses",
                        "courses": ["course-b"],
                        "date": self.date,
                        "holes": 9,
                    },
                )
                self.assertEqual(forecast_resp.status_code, 200)
                self.assertEqual(
                    forecast_resp.json()["booking_links"][0]["url"],
                    "https://b.example.test/tee-times",
                )

                get_resp = client.get("/api/saved-round")
                self.assertEqual(get_resp.status_code, 200)
                self.assertEqual(get_resp.json()["round"]["course_id"], course_id)
                self.assertIsNone(get_resp.json()["round"]["booking_url"])

    def test_app_js_reuses_booking_link_builder_for_saved_round_panel(self) -> None:
        client = self._make_client(lambda *a, **kw: _make_hourly(self.date))
        js_resp = client.get("/static/app.js")
        self.assertEqual(js_resp.status_code, 200)
        js = js_resp.text
        self.assertIn("function createBookingLink(url)", js)
        self.assertIn("createBookingLink(r.booking_url)", js)
        self.assertIn("createBookingLink(item.url)", js)

    def test_recheck_endpoint_returns_baseline_changes_and_rejects_client_baseline(self) -> None:
        client = self._make_client(lambda *a, **kw: _make_hourly(self.date))
        rejected = client.post(
            "/api/saved-round",
            json={
                "course_id": "torrey-pines-south",
                "date": self.date,
                "holes": 9,
                "start_time": "10:00",
                "baseline_metrics": {"avg_wind_mph": 1.0},
            },
        )
        self.assertEqual(rejected.status_code, 422)

        self.assertEqual(
            client.post(
                "/api/saved-round",
                json={
                    "course_id": "torrey-pines-south",
                    "date": self.date,
                    "holes": 9,
                    "start_time": "10:00",
                },
            ).status_code,
            200,
        )
        original_bytes = self.saved_round_path.read_bytes()

        # Threshold crossing on wind + rain probability.
        client_cross = self._make_client(
            lambda *a, **kw: _make_hourly(self.date, wind_mph=15.0, precip_prob=40.0)
        )
        r_cross = client_cross.post("/api/saved-round/recheck")
        self.assertEqual(r_cross.status_code, 200)
        body = r_cross.json()
        self.assertEqual(body["status"], "no_longer_qualifies")
        self.assertTrue(body["has_baseline"])
        self.assertTrue(any("crossed max" in line for line in body["changes"]))
        self.assertEqual(self.saved_round_path.read_bytes(), original_bytes)

        # Incomplete forecast returns no deltas.
        client_inc = self._make_client(
            lambda *a, **kw: [h for h in _make_hourly(self.date) if h["time"] != f"{self.date}T12:00"]
        )
        r_inc = client_inc.post("/api/saved-round/recheck")
        self.assertEqual(r_inc.status_code, 200)
        self.assertEqual(r_inc.json()["status"], "forecast_incomplete")
        self.assertEqual(r_inc.json()["changes"], [])
        self.assertEqual(self.saved_round_path.read_bytes(), original_bytes)


class ManageFavoritesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.date = "2026-12-30"
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.favorites_path = self.tmp_path / "favorites.json"
        self.real_catalog = load_courses(agent.DEFAULT_COURSES_PATH)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _make_fetch(self, by_id: dict[str, list[dict[str, object]]]):
        calls: list[str] = []

        def fake_fetch(course, start_date=None, end_date=None, **_kwargs):
            calls.append(course["id"])
            return by_id[course["id"]]

        return fake_fetch, calls

    def test_malformed_request_bodies_return_422_and_preserve_file(self) -> None:
        self.favorites_path.write_text(json.dumps(["the-loma-club"]), encoding="utf-8")
        original = self.favorites_path.read_bytes()
        client = TestClient(create_app(favorites_path=self.favorites_path))

        for bad_body in (
            {},
            {"course_ids": "the-loma-club"},
            {"course_ids": [123]},
            {"course_ids": ["the-loma-club"], "extra": True},
        ):
            resp = client.put("/api/favorites", json=bad_body)
            self.assertEqual(resp.status_code, 422, msg=str(bad_body))

        self.assertEqual(self.favorites_path.read_bytes(), original)

    def test_rule_violations_return_400_and_preserve_previous_file(self) -> None:
        self.favorites_path.write_text(
            json.dumps(["mission-bay-golf-course", "the-loma-club"]),
            encoding="utf-8",
        )
        original = self.favorites_path.read_bytes()
        client = TestClient(create_app(favorites_path=self.favorites_path))

        empty_resp = client.put("/api/favorites", json={"course_ids": []})
        self.assertEqual(empty_resp.status_code, 400)
        self.assertEqual(empty_resp.json()["error"], "Choose 1–3 courses.")

        cases = [
            ["the-loma-club", "the-loma-club"],
            ["not-a-course"],
            ["The Loma Club"],
            [" the-loma-club "],
            [""],
            [
                "balboa-park-golf-course",
                "balboa-park-9-hole-course",
                "mission-bay-golf-course",
                "the-loma-club",
            ],
        ]
        for ids in cases:
            resp = client.put("/api/favorites", json={"course_ids": ids})
            self.assertEqual(resp.status_code, 400, msg=str(ids))
            self.assertNotIn(str(self.tmp_path), resp.text)

        self.assertEqual(self.favorites_path.read_bytes(), original)

    def test_recover_from_missing_and_malformed_file_then_persist_and_forecast(self) -> None:
        forecasts = {
            "balboa-park-golf-course": _make_hourly(self.date, wind_mph=5.0, gust_mph=8.0),
            "torrey-pines-south": _make_hourly(self.date, wind_mph=8.0, gust_mph=12.0),
            "the-loma-club": _make_hourly(self.date, wind_mph=6.0, gust_mph=9.0),
        }
        fake_fetch, calls = self._make_fetch(forecasts)

        # 1. Missing file recovery
        client_missing = TestClient(create_app(favorites_path=self.favorites_path, fetch_fn=fake_fetch))
        self.assertFalse(client_missing.get("/api/courses").json()["favorites"]["configured"])
        save_1 = client_missing.put(
            "/api/favorites",
            json={"course_ids": ["the-loma-club"]},
        )
        self.assertEqual(save_1.status_code, 200)
        self.assertEqual(
            save_1.json(),
            {"configured": True, "course_ids": ["the-loma-club"], "error": None},
        )
        self.assertEqual(json.loads(self.favorites_path.read_text(encoding="utf-8")), ["the-loma-club"])

        # 2. Malformed file recovery
        self.favorites_path.write_text("{broken json", encoding="utf-8")
        client_bad = TestClient(create_app(favorites_path=self.favorites_path, fetch_fn=fake_fetch))
        self.assertFalse(client_bad.get("/api/courses").json()["favorites"]["configured"])
        new_ids = ["balboa-park-golf-course", "torrey-pines-south"]
        save_2 = client_bad.put("/api/favorites", json={"course_ids": new_ids})
        self.assertEqual(save_2.status_code, 200)
        self.assertEqual(save_2.json()["course_ids"], new_ids)

        # 3. Reload persistence (fresh app + CLI load_favorites)
        fresh_client = TestClient(create_app(favorites_path=self.favorites_path, fetch_fn=fake_fetch))
        fav_state = fresh_client.get("/api/courses").json()["favorites"]
        self.assertTrue(fav_state["configured"])
        self.assertEqual(fav_state["course_ids"], new_ids)
        cli_loaded = [c["id"] for c in agent.load_favorites(self.favorites_path, self.real_catalog)]
        self.assertEqual(cli_loaded, new_ids)

        # 4. My favorites forecast uses exactly the newly saved IDs
        calls.clear()
        fc_resp = fresh_client.post(
            "/api/forecast",
            json={"mode": "favorites", "date": self.date, "holes": 9, "finish_by": "16:00"},
        )
        self.assertEqual(fc_resp.status_code, 200)
        body = fc_resp.json()
        self.assertTrue(body["is_favorites"])
        self.assertEqual(set(calls), set(new_ids))
        self.assertEqual(
            {entry["course_id"] for entry in body["ranked_courses"]},
            set(new_ids),
        )

    def test_failed_atomic_write_preserves_previous_file_and_hides_paths(self) -> None:
        self.favorites_path.write_text(json.dumps(["mission-bay-golf-course"]), encoding="utf-8")
        original = self.favorites_path.read_bytes()
        client = TestClient(create_app(favorites_path=self.favorites_path))

        with patch("agent.os.replace", side_effect=OSError("disk full")):
            resp = client.put("/api/favorites", json={"course_ids": ["the-loma-club"]})

        self.assertEqual(resp.status_code, 500)
        self.assertNotIn(str(self.tmp_path), resp.text)
        self.assertIn("previous favorites were kept", resp.json()["error"])
        self.assertEqual(self.favorites_path.read_bytes(), original)

    def test_manage_favorites_ui_markup_and_js_guards(self) -> None:
        client = TestClient(create_app(favorites_path=self.favorites_path))
        html = client.get("/").text
        js = client.get("/static/app.js").text
        self.assertIn('id="manage-favorites-btn"', html)
        self.assertIn('id="favorites-editor"', html)
        self.assertIn("Save favorites", html)
        self.assertIn("Cancel", html)
        self.assertIn("/api/favorites", js)
        self.assertIn("Choose 1–3 courses.", js)
        self.assertIn("favoritesEditorOpen", js)
        self.assertIn("favoritesDraftIds", js)
        self.assertIn("Changes since saved", js)
        self.assertIn("data-saved-round-changes", js)


class FallbackReasonNoteTests(unittest.TestCase):
    def test_fallback_banner_shows_top_fallback_reason_from_favorites_fixture(self) -> None:
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")

        app_js = (Path(__file__).resolve().parent.parent / "static" / "app.js").read_text(
            encoding="utf-8"
        )
        fixture_path = Path(__file__).resolve().parent / "fixtures" / "favorites_comparison_sample.json"
        fixture_text = fixture_path.read_text(encoding="utf-8")

        harness = f"""
const fs = require("fs");
class FakeNode {{
  constructor(tag) {{
    this.tagName = String(tag).toUpperCase();
    this.className = "";
    this.textContent = "";
    this.children = [];
    this.attrs = {{}};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.style = {{}};
    this.listeners = {{}};
  }}
  get firstChild() {{ return this.children[0] || null; }}
  appendChild(child) {{ this.children.push(child); return child; }}
  removeChild(child) {{
    const i = this.children.indexOf(child);
    if (i >= 0) this.children.splice(i, 1);
    return child;
  }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  addEventListener(type, fn) {{ this.listeners[type] = fn; }}
  querySelector() {{ return null; }}
  querySelectorAll() {{ return []; }}
}}
const byId = new Map();
const getEl = (id) => {{
  if (!byId.has(id)) byId.set(id, new FakeNode("div"));
  return byId.get(id);
}};
global.document = {{
  createElement: (tag) => new FakeNode(tag),
  createTextNode: (text) => ({{ textContent: String(text), children: [] }}),
  createDocumentFragment: () => ({{ children: [], appendChild(c) {{ this.children.push(c); return c; }} }}),
  getElementById: getEl,
  querySelectorAll: () => [],
}};
global.window = {{ confirm: () => false }};
global.fetch = async () => ({{ ok: false, json: async () => ({{}}) }});

const src = {json.dumps(app_js)}.replace(
  "  setDefaultDate();",
  "  global.__renderResults = renderResults;\\n  setDefaultDate();"
);
eval(src);

function allText(node) {{
  return [node.textContent || "", ...node.children.map(allText)].filter(Boolean).join("\\n");
}}
function findByClass(node, cls) {{
  const out = [];
  if ((node.className || "").split(/\\s+/).includes(cls)) out.push(node);
  for (const c of node.children) out.push(...findByClass(c, cls));
  return out;
}}

const results = getEl("results-content");
const fixture = {fixture_text};
global.__renderResults(fixture);
const notes = findByClass(results, "cutoff-note").map((n) => n.textContent);
const rows = findByClass(results, "scorecard-row");
const topRowReason = findByClass(rows[0], "reasons-list")[0].children[0].textContent;

const emptyTop = JSON.parse(JSON.stringify(fixture));
emptyTop.ranked_courses[0].reasons = [];
emptyTop.ranked_courses[0].best_window.reasons = [];
global.__renderResults(emptyTop);
const emptyTopNotes = findByClass(results, "cutoff-note").map((n) => n.textContent);

const qualifying = {{
  mode: "single",
  course: "Mission Bay Golf Course",
  course_id: "mission-bay-golf-course",
  date: "2027-01-02",
  holes: 9,
  estimated_duration_hours: 2,
  finish_by: "16:00",
  status: "ok",
  windows: [{{
    start_time: "2027-01-02T08:00:00-08:00",
    end_time: "2027-01-02T10:00:00-08:00",
    qualified: true,
    metrics: fixture.ranked_courses[0].best_window.metrics,
    reasons: ["should not appear under qualifying banner"],
  }}],
}};
global.__renderResults(qualifying);
const qualifyingNotes = findByClass(results, "cutoff-note").map((n) => n.textContent);

const singleFallback = {{
  mode: "single",
  course: "Mission Bay Golf Course",
  course_id: "mission-bay-golf-course",
  date: "2027-01-02",
  holes: 9,
  estimated_duration_hours: 2,
  finish_by: "16:00",
  status: "fallback",
  fallback: {{
    window: fixture.ranked_courses[0].best_window,
  }},
}};
global.__renderResults(singleFallback);
const singleNotes = findByClass(results, "cutoff-note").map((n) => n.textContent);

console.log(JSON.stringify({{ notes, topRowReason, emptyTopNotes, qualifyingNotes, singleNotes }}));
"""
        proc = subprocess.run([node, "-e", harness], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)

        expected = (
            f"One reason this window missed your preferences: {out['topRowReason']}."
        )
        self.assertEqual(out["topRowReason"], "rain probability exceeds max (94% > 20%)")
        self.assertIn(expected, out["notes"])
        self.assertIn(expected, out["singleNotes"])
        self.assertTrue(
            all("One reason this window missed your preferences:" not in line for line in out["emptyTopNotes"]),
            out["emptyTopNotes"],
        )
        self.assertTrue(
            all("One reason this window missed your preferences:" not in line for line in out["qualifyingNotes"]),
            out["qualifyingNotes"],
        )

    def test_search_changed_notice_tracks_visible_scorecard_settings(self) -> None:
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")

        repo_root = Path(__file__).resolve().parent.parent
        html = (repo_root / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="results-changed-note"', html)
        self.assertIn("Search settings changed. Find playing windows to update these results.", html)

        app_js = (repo_root / "static" / "app.js").read_text(encoding="utf-8")
        fixture_text = (
            Path(__file__).resolve().parent / "fixtures" / "favorites_comparison_sample.json"
        ).read_text(encoding="utf-8")

        harness = f"""
class FakeNode {{
  constructor(tag) {{
    this.tagName = String(tag).toUpperCase();
    this.className = "";
    this.textContent = "";
    this.children = [];
    this.attrs = {{}};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.style = {{}};
    this.listeners = {{}};
  }}
  get firstChild() {{ return this.children[0] || null; }}
  appendChild(child) {{ this.children.push(child); return child; }}
  removeChild(child) {{
    const i = this.children.indexOf(child);
    if (i >= 0) this.children.splice(i, 1);
    return child;
  }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  addEventListener(type, fn) {{
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(fn);
  }}
  emit(type) {{
    for (const fn of this.listeners[type] || []) fn({{ preventDefault() {{}} }});
  }}
  querySelector() {{ return null; }}
  querySelectorAll() {{ return []; }}
}}

const byId = new Map();
const getEl = (id) => {{
  if (!byId.has(id)) byId.set(id, new FakeNode("div"));
  return byId.get(id);
}};

let currentMode = "favorites";
let currentHoles = 18;
const holes18 = new FakeNode("input");
const holes9 = new FakeNode("input");
const form = getEl("forecast-form");
form.querySelector = (sel) => {{
  if (sel === 'input[name="selection_mode"]:checked') return {{ value: currentMode }};
  if (sel === 'input[name="holes"]:checked') return {{ value: String(currentHoles) }};
  return null;
}};
form.querySelectorAll = (sel) => {{
  if (sel === 'input[name="holes"]') return [holes18, holes9];
  return [];
}};

global.document = {{
  createElement: (tag) => new FakeNode(tag),
  createTextNode: (text) => ({{ textContent: String(text), children: [] }}),
  createDocumentFragment: () => ({{ children: [], appendChild(c) {{ this.children.push(c); return c; }} }}),
  getElementById: getEl,
  querySelectorAll: () => [],
}};
global.window = {{ confirm: () => false }};

const fixture = {fixture_text};
let fetchCount = 0;
let nextHandler = async () => ({{ ok: true, json: async () => ({{ ...fixture, holes: currentHoles }}) }});
global.fetch = async (url, opts) => {{
  if (url === "/api/forecast") {{
    fetchCount += 1;
    return nextHandler(url, opts);
  }}
  return {{ ok: false, json: async () => ({{}}) }};
}};

const src = {json.dumps(app_js)}.replace(
  "  setDefaultDate();",
  "  global.__app = {{ state, onSubmit, syncSearchChangedNote }};\\n  setDefaultDate();"
);
eval(src);

(async () => {{
  const note = getEl("results-changed-note");
  getEl("round-date").value = "2027-01-02";
  global.__app.state.favorites = {{ configured: true, course_ids: ["mission-bay-golf-course"], error: null }};

  // 1. Submit 18-hole forecast
  await global.__app.onSubmit({{ preventDefault() {{}} }});
  const after18Hidden = note.hidden;
  const fetchesAfter18 = fetchCount;

  // 2. Switch to 9 holes (no fetch)
  currentHoles = 9;
  holes9.emit("change");
  const afterSwitch9Hidden = note.hidden;
  const fetchesAfterSwitch9 = fetchCount;

  // 3. Switch back to 18 holes -> clears
  currentHoles = 18;
  holes18.emit("change");
  const afterRevert18Hidden = note.hidden;

  // 4. Switch to 9 and simulate failed comparison
  currentHoles = 9;
  holes9.emit("change");
  const keyBeforeFail = global.__app.state.lastSearchKey;
  nextHandler = async () => ({{ ok: false, json: async () => ({{ error: "boom" }}) }});
  await global.__app.onSubmit({{ preventDefault() {{}} }});
  const keyAfterFail = global.__app.state.lastSearchKey;
  const hasScorecardAfterFail = global.__app.state.hasScorecard;
  const noteHiddenAfterFail = note.hidden;

  // Simulate old scorecard still visible with preserved key -> notice stays visible
  global.__app.state.hasScorecard = true;
  global.__app.syncSearchChangedNote();
  const noteHiddenIfScorecardRemains = note.hidden;

  // 5. Retry 9-hole forecast successfully -> clears
  nextHandler = async () => ({{ ok: true, json: async () => ({{ ...fixture, holes: 9 }}) }});
  await global.__app.onSubmit({{ preventDefault() {{}} }});
  const afterRetry9Hidden = note.hidden;

  // 6. Edit form while request is pending -> new scorecard marked stale immediately
  let resolvePending;
  nextHandler = () => new Promise((resolve) => {{ resolvePending = resolve; }});
  const pending = global.__app.onSubmit({{ preventDefault() {{}} }});
  currentHoles = 18;
  holes18.emit("change");
  resolvePending({{ ok: true, json: async () => ({{ ...fixture, holes: 9 }}) }});
  await pending;
  const afterPendingEditHidden = note.hidden;

  console.log(JSON.stringify({{
    after18Hidden,
    fetchesAfter18,
    afterSwitch9Hidden,
    fetchesAfterSwitch9,
    afterRevert18Hidden,
    keyPreservedOnFail: keyBeforeFail === keyAfterFail && keyAfterFail.length > 0,
    hasScorecardAfterFail,
    noteHiddenAfterFail,
    noteHiddenIfScorecardRemains,
    afterRetry9Hidden,
    afterPendingEditHidden,
  }}));
}})();
"""
        proc = subprocess.run([node, "-e", harness], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)

        self.assertTrue(out["after18Hidden"])
        self.assertEqual(out["fetchesAfter18"], 1)
        self.assertFalse(out["afterSwitch9Hidden"])
        self.assertEqual(out["fetchesAfterSwitch9"], 1)
        self.assertTrue(out["afterRevert18Hidden"])
        self.assertTrue(out["keyPreservedOnFail"])
        self.assertTrue(out["hasScorecardAfterFail"])
        self.assertFalse(out["noteHiddenAfterFail"])
        self.assertFalse(out["noteHiddenIfScorecardRemains"])
        self.assertTrue(out["afterRetry9Hidden"])
        self.assertFalse(out["afterPendingEditHidden"])

    def test_scorecard_refresh_labels_summary_and_expandable_fallback_reasons(self) -> None:
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")

        repo_root = Path(__file__).resolve().parent.parent
        html = (repo_root / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="submit-btn"', html)
        self.assertIn("Find playing windows", html)
        self.assertIn("heading-mark", html)
        self.assertIn('tabindex="-1"', html)

        app_js = (repo_root / "static" / "app.js").read_text(encoding="utf-8")
        fixture_text = (
            Path(__file__).resolve().parent / "fixtures" / "favorites_comparison_sample.json"
        ).read_text(encoding="utf-8")

        harness = f"""
class FakeNode {{
  constructor(tag) {{
    this.tagName = String(tag).toUpperCase();
    this.className = "";
    this.textContent = "";
    this.children = [];
    this.attrs = {{}};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.style = {{}};
  }}
  get firstChild() {{ return this.children[0] || null; }}
  appendChild(child) {{ this.children.push(child); return child; }}
  removeChild(child) {{
    const i = this.children.indexOf(child);
    if (i >= 0) this.children.splice(i, 1);
    return child;
  }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  addEventListener() {{}}
  querySelector() {{ return null; }}
  querySelectorAll() {{ return []; }}
}}
const elements = new Map();
function getEl(id) {{
  if (!elements.has(id)) elements.set(id, new FakeNode("div"));
  return elements.get(id);
}}
global.document = {{
  getElementById: getEl,
  createElement: (tag) => new FakeNode(tag),
  createTextNode: (text) => ({{ textContent: String(text), children: [] }}),
  createDocumentFragment: () => ({{ children: [], appendChild(c) {{ this.children.push(c); return c; }} }}),
  querySelectorAll: () => [],
}};
global.window = {{}};
global.fetch = async () => ({{ ok: true, json: async () => ({{}}) }});
const src = {json.dumps(app_js)}.replace(
  "setDefaultDate();",
  "global.__renderResults = renderResults; return;"
);
eval(src);

function allText(node) {{
  const out = [];
  if (node.textContent) out.push(node.textContent);
  for (const child of node.children || []) out.push(...allText(child));
  return out;
}}
function findByClass(node, cls) {{
  const out = [];
  if ((node.className || "").split(/\\s+/).includes(cls)) out.push(node);
  for (const child of node.children || []) out.push(...findByClass(child, cls));
  return out;
}}
function findByTag(node, tag) {{
  const out = [];
  if (node.tagName === tag.toUpperCase()) out.push(node);
  for (const child of node.children || []) out.push(...findByTag(child, tag));
  return out;
}}

const fixture = {fixture_text};
global.__renderResults({{ mode: "comparison", is_favorites: true, ...fixture, booking_links: [] }});
const results = getEl("results-content");
const texts = allText(results);
const rows = findByClass(results, "scorecard-row");
const firstRow = rows[0];
const details = findByTag(firstRow, "details");
const summaryText = details.length ? findByTag(details[0], "summary")[0].textContent : "";
const extraItems = details.length ? findByTag(details[0], "li").map((n) => n.textContent) : [];
const topReason = findByClass(firstRow, "reasons-list")[0].children[0].textContent;
const windowLabels = findByClass(firstRow, "window-label").map((n) => n.textContent);
const summaryTitles = findByClass(firstRow, "summary-title").map((n) => n.textContent);

console.log(JSON.stringify({{
  hasCompactClass: firstRow.className.includes("compact-row"),
  windowLabels,
  summaryTitles,
  hasPeakChance: texts.includes("Peak rain chance"),
  hasTotalRain: texts.includes("Total rainfall"),
  hasAvgWind: texts.includes("Avg wind"),
  hasPeakGusts: texts.includes("Peak gusts"),
  topReason,
  summaryText,
  extraItems,
}}));
"""
        proc = subprocess.run([node, "-e", harness], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)

        self.assertTrue(out["hasCompactClass"])
        self.assertEqual(out["windowLabels"], ["Playing window"])
        self.assertEqual(out["summaryTitles"], ["Temp", "Rain", "Wind", "Cloud cover"])
        self.assertTrue(out["hasPeakChance"])
        self.assertTrue(out["hasTotalRain"])
        self.assertTrue(out["hasAvgWind"])
        self.assertTrue(out["hasPeakGusts"])
        self.assertEqual(out["topReason"], "rain probability exceeds max (94% > 20%)")
        self.assertEqual(out["summaryText"], "More reasons (2)")
        self.assertEqual(
            out["extraItems"],
            [
                "wind exceeds max (22.4 mph > 15.0 mph)",
                "gusts exceed max (27 mph > 22 mph)",
            ],
        )

    def test_avg_wind_half_to_even_matches_python_reason_text(self) -> None:
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")

        # Confirm Python reason formatting produces 5.2 mph for raw 5.25 mph.
        from ranking import evaluate_round_window

        date = "2027-01-02"
        hourly = [
            {
                "time": f"{date}T{hour:02d}:00",
                "temperature_f": 68.0,
                "wind_mph": 5.0 if hour % 2 == 0 else 5.5,
                "wind_gust_mph": 8.0,
                "cloud_cover_pct": 15.0,
                "precip_prob": 0.0,
                "precip_in": 0.0,
            }
            for hour in range(24)
        ]
        win1 = evaluate_round_window(hourly, f"{date}T08:00", preferences={"round_hours": 2})
        win2 = evaluate_round_window(hourly, f"{date}T09:00", preferences={"round_hours": 2})
        self.assertEqual(win1["metrics"]["avg_wind_mph"], 5.25)
        self.assertTrue(any("avg 5.2 mph" in r for r in win1["reasons"]), win1["reasons"])

        repo_root = Path(__file__).resolve().parent.parent
        app_js = (repo_root / "static" / "app.js").read_text(encoding="utf-8")
        single_payload = {
            "mode": "single",
            "status": "ok",
            "course": "Torrey Pines South",
            "course_id": "torrey-pines-south",
            "date": date,
            "holes": 9,
            "estimated_duration_hours": 2,
            "finish_by": None,
            "windows": [win1, win2],
            "booking_links": [],
        }

        harness = f"""
class FakeNode {{
  constructor(tag) {{
    this.tagName = String(tag).toUpperCase();
    this.className = "";
    this.textContent = "";
    this.children = [];
    this.attrs = {{}};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.style = {{}};
  }}
  get firstChild() {{ return this.children[0] || null; }}
  appendChild(child) {{ this.children.push(child); return child; }}
  removeChild(child) {{
    const i = this.children.indexOf(child);
    if (i >= 0) this.children.splice(i, 1);
    return child;
  }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  addEventListener() {{}}
  querySelector() {{ return null; }}
  querySelectorAll() {{ return []; }}
}}
const elements = new Map();
function getEl(id) {{
  if (!elements.has(id)) elements.set(id, new FakeNode("div"));
  return elements.get(id);
}}
global.document = {{
  getElementById: getEl,
  createElement: (tag) => new FakeNode(tag),
  createTextNode: (text) => ({{ textContent: String(text), children: [] }}),
  createDocumentFragment: () => ({{ children: [], appendChild(c) {{ this.children.push(c); return c; }} }}),
  querySelectorAll: () => [],
}};
global.window = {{}};
global.fetch = async () => ({{ ok: true, json: async () => ({{}}) }});
const src = {json.dumps(app_js)}.replace(
  "setDefaultDate();",
  "global.__renderResults = renderResults; global.__buildMetricsGrid = buildMetricsGrid; return;"
);
eval(src);

function findByClass(node, cls) {{
  const out = [];
  if ((node.className || "").split(/\\s+/).includes(cls)) out.push(node);
  for (const child of node.children || []) out.push(...findByClass(child, cls));
  return out;
}}
function findByTag(node, tag) {{
  const out = [];
  if (node.tagName === tag.toUpperCase()) out.push(node);
  for (const child of node.children || []) out.push(...findByTag(child, tag));
  return out;
}}

const payload = {json.dumps(single_payload)};
global.__renderResults(payload);
const results = getEl("results-content");

const summaryLines = findByClass(results, "summary-line");
const avgWindSummaryLine = summaryLines.find((n) => n.children[0].textContent === "Avg wind");
const summaryAvgWind = avgWindSummaryLine ? avgWindSummaryLine.children[1].textContent : "";

const reasonTexts = findByClass(results, "reasons-list")[0].children.map((n) => n.textContent);
const altTable = findByClass(results, "alt-table")[0];
const altFirstRow = findByTag(findByTag(altTable, "tbody")[0], "tr")[0];
const altAvgWind = altFirstRow.children[4].textContent;

const savedGrid = global.__buildMetricsGrid(payload.windows[0].metrics);
const savedAvgWindLine = findByClass(savedGrid, "metric").find((n) => n.children[0].textContent === "Avg wind");
const savedAvgWind = savedAvgWindLine ? savedAvgWindLine.children[1].textContent : "";

console.log(JSON.stringify({{
  summaryAvgWind,
  altAvgWind,
  savedAvgWind,
  reasonTexts,
}}));
"""
        proc = subprocess.run([node, "-e", harness], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)

        self.assertEqual(out["summaryAvgWind"], "5.2 mph")
        self.assertEqual(out["altAvgWind"], "5.2 mph")
        self.assertEqual(out["savedAvgWind"], "5.2 mph")
        self.assertTrue(any("avg 5.2 mph" in r for r in out["reasonTexts"]), out["reasonTexts"])


if __name__ == "__main__":
    unittest.main()
