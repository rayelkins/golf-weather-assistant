"""Minimal local-only FastAPI web UI for Golf Weather Assistant.

Serves the form-first forecast page and structured JSON API from 127.0.0.1.
Uses shared Python logic from agent.py, weather.py, and ranking.py without
requiring Ollama or mutating CLI capture globals.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import json
import os
from pathlib import Path
import threading
from typing import Any, Callable, Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
import uvicorn

from agent import (
    DEFAULT_COURSES_PATH,
    DEFAULT_FAVORITES_PATH,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_SAVED_ROUND_PATH,
    MAX_COMPARISON_COURSES,
    enrich_booking_links,
    load_favorites,
    load_saved_round,
    recheck_saved_round,
    run_agent_request,
    run_course_comparison,
    run_single_course_forecast,
    save_favorites,
    save_round,
)
from ranking import DEFAULT_ROUND_PREFERENCES
from weather import fetch_forecast, load_courses, validate_booking_url

APP_ROOT = Path(__file__).resolve().parent
STATIC_DIR = APP_ROOT / "static"
LOCAL_BIND_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_ASK_TIMEOUT_SECONDS = 90.0
MAX_PROMPT_LENGTH = 500
ASK_BUSY_MESSAGE = "The previous request is still running. Wait a moment, or use Check weather."
SAVED_ROUND_BUSY_MESSAGE = "A save, recheck, or clear is already running. Wait a moment and try again."
FAVORITES_BUSY_MESSAGE = "Favorites are already being saved. Wait a moment and try again."


class ForecastRequest(BaseModel):
    mode: Literal["courses", "favorites"] = "courses"
    courses: list[str] = Field(default_factory=list)
    date: str
    holes: int = 18
    finish_by: str | None = None


class SaveRoundRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course_id: str
    date: str
    holes: int
    start_time: str
    finish_by: str | None = None


class FavoritesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course_ids: list[str]


class AskRequest(BaseModel):
    prompt: str


def _sanitize_favorites_save_error(message: str) -> str:
    """Return a user-safe favorites validation error without exposing local paths."""
    if "non-empty JSON list" in message:
        return "Choose 1–3 courses."
    if "at most" in message:
        return f"Choose 1–3 courses (at most {MAX_COMPARISON_COURSES} distinct canonical course IDs)."
    if "Duplicate course ID" in message:
        return "Favorites must contain distinct course IDs. Remove duplicates and try again."
    if "Unknown course ID" in message:
        return "Favorites must use exact canonical course IDs from the course catalog."
    if "Invalid entry" in message:
        return "Favorites must contain non-empty canonical course IDs."
    return f"Choose 1–{MAX_COMPARISON_COURSES} distinct canonical course IDs."


def _get_favorites_status(
    favorites_path: Path,
    catalog: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return user-facing favorites status without exposing local paths or raw errors."""
    if not favorites_path.exists():
        return {
            "configured": False,
            "course_ids": [],
            "error": (
                "No favorites configured yet. Create favorites.json in the project root "
                "with 1 to 3 canonical course IDs from courses.json, or select courses manually."
            ),
        }

    try:
        raw_text = favorites_path.read_text(encoding="utf-8")
    except OSError:
        return {
            "configured": False,
            "course_ids": [],
            "error": (
                "favorites.json could not be read. Check file permissions or select courses manually."
            ),
        }

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return {
            "configured": False,
            "course_ids": [],
            "error": (
                "favorites.json could not be parsed as valid JSON. "
                "Fix the file or select courses manually."
            ),
        }

    if not isinstance(parsed, list) or not parsed:
        return {
            "configured": False,
            "course_ids": [],
            "error": (
                "favorites.json is empty or not a JSON list. "
                "Add 1 to 3 canonical course IDs, or select courses manually."
            ),
        }

    try:
        resolved = load_favorites(favorites_path, catalog)
    except ValueError as exc:
        msg = str(exc)
        if "at most" in msg:
            safe_error = (
                f"favorites.json has more than {MAX_COMPARISON_COURSES} courses. "
                f"Keep 1 to {MAX_COMPARISON_COURSES} distinct canonical course IDs, or select courses manually."
            )
        elif "Duplicate course ID" in msg:
            safe_error = (
                "favorites.json contains duplicate course IDs. "
                "Use distinct canonical course IDs, or select courses manually."
            )
        elif "Unknown course ID" in msg:
            safe_error = (
                "favorites.json contains an unknown course ID. "
                "Use exact canonical 'id' values from courses.json, or select courses manually."
            )
        else:
            safe_error = (
                "favorites.json could not be validated. "
                f"Use a JSON list of 1 to {MAX_COMPARISON_COURSES} canonical course IDs, or select courses manually."
            )
        return {
            "configured": False,
            "course_ids": [],
            "error": safe_error,
        }

    return {
        "configured": True,
        "course_ids": [course["id"] for course in resolved],
        "error": None,
    }


def _is_forecast_service_error(message: str) -> bool:
    prefixes = (
        "Open-Meteo",
        "Refusing HTTP redirect",
        "Failed reading Open-Meteo",
        "Invalid JSON from Open-Meteo",
        "Blocked unexpected forecast URL",
    )
    return any(message.startswith(prefix) for prefix in prefixes)


def _sanitize_forecast_failures(result: dict[str, Any]) -> dict[str, Any]:
    if "forecast_failures" not in result:
        return result
    sanitized_failures = []
    for failure in result.get("forecast_failures", []):
        err_text = str(failure.get("error", ""))
        sanitized_failures.append(
            {
                "course": failure.get("course", ""),
                "error": (
                    "Unable to fetch forecast data for this course."
                    if _is_forecast_service_error(err_text)
                    else err_text
                ),
            }
        )
    return {**result, "forecast_failures": sanitized_failures}


def _is_ollama_unavailable_error(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionError, OSError)):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "connection refused",
            "failed to connect",
            "cannot connect",
            "ollama",
            "strands/ollama dependencies are not installed",
            "model '",
            "not found",
        )
    )


def _resolve_ask_timeout(explicit_timeout: float | None) -> float:
    if explicit_timeout is not None:
        if explicit_timeout <= 0:
            raise ValueError("ask_timeout_seconds must be positive.")
        return float(explicit_timeout)
    raw = os.getenv("ASK_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return DEFAULT_ASK_TIMEOUT_SECONDS
    parsed = float(raw)
    if parsed <= 0:
        raise ValueError("ASK_TIMEOUT_SECONDS must be positive.")
    return parsed


def _public_saved_round(
    saved: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return the browser-safe subset of a validated saved round."""
    catalog_by_id = {
        c["id"]: c for c in catalog if isinstance(c.get("id"), str)
    }
    course_record = catalog_by_id.get(saved["course_id"])
    booking_url = (
        validate_booking_url(course_record.get("booking_url"))
        if course_record
        else None
    )
    return {
        "course_id": saved["course_id"],
        "course_name": saved["course_name"],
        "date": saved["date"],
        "holes": saved["holes"],
        "finish_by": saved["finish_by"],
        "start_time": saved["start_time"],
        "end_time": saved["end_time"],
        "saved_at": saved.get("saved_at"),
        "booking_url": booking_url,
    }


def _sanitize_saved_round_error(message: str) -> str:
    """Return a user-safe saved-round error without exposing local filesystem paths."""
    if "Invalid JSON" in message:
        return "saved_round.json could not be parsed as valid JSON. Fix or remove it, or save a qualifying round."
    if "Could not read saved round" in message:
        return "saved_round.json could not be read. Check file permissions or remove it."
    if "Could not write saved round" in message:
        return "saved_round.json could not be written. Check directory permissions and try again."
    if "Unknown course_id" in message:
        return "saved_round.json references an unknown course ID."
    if "missing required field" in message or "must be a JSON object" in message:
        return "saved_round.json is missing required fields or has an invalid format."
    if "inconsistent" in message or "does not match" in message or "exceeds the saved cutoff" in message:
        return "saved_round.json has inconsistent saved fields and could not be validated."
    if "No saved round found" in message:
        return "No saved round found yet."
    return "saved_round.json could not be validated."


def _get_saved_round_status(
    saved_round_path: Path,
    catalog: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return user-facing saved round status without exposing local paths."""
    if not saved_round_path.exists():
        return {"saved": False, "round": None, "error": None}
    try:
        saved, _ = load_saved_round(saved_round_path, catalog)
    except ValueError as exc:
        return {"saved": False, "round": None, "error": _sanitize_saved_round_error(str(exc))}
    return {"saved": True, "round": _public_saved_round(saved, catalog), "error": None}


def create_app(
    *,
    courses_path: Path | None = None,
    favorites_path: Path | None = None,
    saved_round_path: Path | None = None,
    fetch_fn: Callable[..., list[dict[str, Any]]] | None = None,
    ask_fn: Callable[..., dict[str, Any]] | None = None,
    ollama_host: str | None = None,
    ollama_model: str | None = None,
    ask_timeout_seconds: float | None = None,
) -> FastAPI:
    """Create the local FastAPI application using injectable paths and callbacks."""
    active_courses_path = courses_path if courses_path is not None else DEFAULT_COURSES_PATH
    active_favorites_path = favorites_path if favorites_path is not None else DEFAULT_FAVORITES_PATH
    active_saved_round_path = (
        saved_round_path if saved_round_path is not None else DEFAULT_SAVED_ROUND_PATH
    )
    active_fetch = fetch_fn if fetch_fn is not None else fetch_forecast
    active_ask = ask_fn if ask_fn is not None else run_agent_request
    active_ollama_host = ollama_host if ollama_host is not None else os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
    active_ollama_model = ollama_model if ollama_model is not None else os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    active_ask_timeout = _resolve_ask_timeout(ask_timeout_seconds)
    # Single-flight guard: held by the Ask worker thread until it actually exits.
    ask_lock = threading.Lock()
    saved_round_lock = threading.Lock()
    favorites_lock = threading.Lock()

    app = FastAPI(title="Golf Weather Assistant", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/courses")
    def get_courses() -> JSONResponse:
        try:
            catalog = load_courses(active_courses_path)
        except (OSError, ValueError):
            return JSONResponse(
                status_code=500,
                content={"error": "Could not load the course catalog."},
            )

        courses = [
            {
                "id": course["id"],
                "name": course["name"],
                "location": course.get("location", ""),
                "verified": bool(course.get("verified", False)),
            }
            for course in catalog
            if isinstance(course.get("id"), str) and isinstance(course.get("name"), str)
        ]
        defaults = {
            "holes": 18,
            "start_hour": int(DEFAULT_ROUND_PREFERENCES["start_hour"]),
            "end_hour": int(DEFAULT_ROUND_PREFERENCES["end_hour"]),
            "max_precip_total_in": float(DEFAULT_ROUND_PREFERENCES["max_precip_total_in"]),
            "max_precip_prob": float(DEFAULT_ROUND_PREFERENCES["max_precip_prob"]),
            "max_wind_mph": float(DEFAULT_ROUND_PREFERENCES["max_wind_mph"]),
            "max_gust_mph": float(DEFAULT_ROUND_PREFERENCES["max_gust_mph"]),
            "timezone": str(DEFAULT_ROUND_PREFERENCES["timezone"]),
            "max_comparison_courses": MAX_COMPARISON_COURSES,
        }
        favorites = _get_favorites_status(active_favorites_path, catalog)
        return JSONResponse(
            content={
                "courses": courses,
                "defaults": defaults,
                "favorites": favorites,
            }
        )

    @app.put("/api/favorites")
    def put_favorites(payload: FavoritesRequest) -> JSONResponse:
        if not favorites_lock.acquire(blocking=False):
            return JSONResponse(
                status_code=409,
                content={"error": FAVORITES_BUSY_MESSAGE},
            )
        try:
            try:
                catalog = load_courses(active_courses_path)
            except (OSError, ValueError):
                return JSONResponse(
                    status_code=500,
                    content={"error": "Could not load the course catalog."},
                )

            try:
                resolved = save_favorites(payload.course_ids, active_favorites_path, catalog)
            except ValueError as exc:
                return JSONResponse(
                    status_code=400,
                    content={"error": _sanitize_favorites_save_error(str(exc))},
                )
            except OSError:
                return JSONResponse(
                    status_code=500,
                    content={"error": "favorites.json could not be written. Your previous favorites were kept."},
                )

            return JSONResponse(
                content={
                    "configured": True,
                    "course_ids": [course["id"] for course in resolved],
                    "error": None,
                }
            )
        finally:
            favorites_lock.release()

    @app.post("/api/forecast")
    def post_forecast(payload: ForecastRequest) -> JSONResponse:
        try:
            catalog = load_courses(active_courses_path)
        except (OSError, ValueError):
            return JSONResponse(
                status_code=500,
                content={"error": "Could not load the course catalog."},
            )

        finish_by = payload.finish_by.strip() if isinstance(payload.finish_by, str) else None
        if finish_by == "":
            finish_by = None

        if payload.mode == "favorites":
            fav_status = _get_favorites_status(active_favorites_path, catalog)
            if not fav_status["configured"]:
                return JSONResponse(
                    status_code=400,
                    content={"error": fav_status["error"]},
                )
            result, _, _ = run_course_comparison(
                courses=["favorites"],
                date=payload.date,
                holes=payload.holes,
                finish_by=finish_by,
                catalog=catalog,
                favorites_path=active_favorites_path,
                fetch_fn=active_fetch,
            )
            if "error" in result and "status" not in result:
                return JSONResponse(status_code=400, content={"error": result["error"]})
            response_body = {
                "mode": "comparison",
                "is_favorites": True,
                **result,
                "booking_links": enrich_booking_links(result, catalog=catalog),
            }
            return JSONResponse(content=response_body)

        requested_courses = [c.strip() for c in payload.courses if isinstance(c, str) and c.strip()]
        if not requested_courses:
            return JSONResponse(
                status_code=400,
                content={"error": "Select 1 to 3 courses, or choose My favorites."},
            )

        if len(requested_courses) == 1:
            result, _ = run_single_course_forecast(
                course=requested_courses[0],
                date=payload.date,
                holes=payload.holes,
                finish_by=finish_by,
                catalog=catalog,
                fetch_fn=active_fetch,
            )
            if "error" in result and "windows" not in result:
                msg = str(result["error"])
                status_code = 502 if _is_forecast_service_error(msg) else 400
                public_msg = (
                    "Unable to fetch forecast data right now. Please try again shortly."
                    if status_code == 502
                    else msg
                )
                return JSONResponse(status_code=status_code, content={"error": public_msg})
            response_body = {
                "mode": "single",
                "is_favorites": False,
                **result,
                "booking_links": enrich_booking_links(result, catalog=catalog),
            }
            return JSONResponse(content=response_body)

        result, _, _ = run_course_comparison(
            courses=requested_courses,
            date=payload.date,
            holes=payload.holes,
            finish_by=finish_by,
            catalog=catalog,
            favorites_path=active_favorites_path,
            fetch_fn=active_fetch,
        )
        if result.get("status") == "too_many_courses" or ("error" in result and "ranked_courses" not in result):
            return JSONResponse(status_code=400, content={"error": result["error"]})

        result = _sanitize_forecast_failures(result)
        response_body = {
            "mode": "comparison",
            "is_favorites": False,
            **result,
            "booking_links": enrich_booking_links(result, catalog=catalog),
        }
        return JSONResponse(content=response_body)

    @app.get("/api/saved-round")
    def get_saved_round() -> JSONResponse:
        try:
            catalog = load_courses(active_courses_path)
        except (OSError, ValueError):
            return JSONResponse(
                status_code=500,
                content={"error": "Could not load the course catalog."},
            )
        return JSONResponse(content=_get_saved_round_status(active_saved_round_path, catalog))

    @app.post("/api/saved-round")
    def post_saved_round(payload: SaveRoundRequest) -> JSONResponse:
        if not saved_round_lock.acquire(blocking=False):
            return JSONResponse(
                status_code=409,
                content={"error": SAVED_ROUND_BUSY_MESSAGE},
            )
        try:
            try:
                catalog = load_courses(active_courses_path)
            except (OSError, ValueError):
                return JSONResponse(
                    status_code=500,
                    content={"error": "Could not load the course catalog."},
                )

            course_id = payload.course_id.strip()
            catalog_by_id = {c["id"]: c for c in catalog if isinstance(c.get("id"), str)}
            if not course_id or course_id != payload.course_id or course_id not in catalog_by_id:
                return JSONResponse(
                    status_code=400,
                    content={"error": f"Unknown canonical course_id {payload.course_id!r}."},
                )

            finish_by = payload.finish_by.strip() if isinstance(payload.finish_by, str) else None
            if finish_by == "":
                finish_by = None

            result = save_round(
                course=course_id,
                date=payload.date,
                holes=payload.holes,
                finish_by=finish_by,
                start_time=payload.start_time,
                saved_round_path=active_saved_round_path,
                catalog=catalog,
                fetch_fn=active_fetch,
            )
            if "error" in result:
                msg = str(result["error"])
                if msg.startswith("Forecast unavailable:"):
                    return JSONResponse(
                        status_code=502,
                        content={"error": "Unable to fetch forecast data right now. Your saved round was not changed."},
                    )
                if msg.startswith("Could not write saved round"):
                    return JSONResponse(
                        status_code=500,
                        content={"error": _sanitize_saved_round_error(msg)},
                    )
                return JSONResponse(status_code=400, content={"error": msg})

            return JSONResponse(
                content={
                    "saved": True,
                    "round": _public_saved_round(result["saved_round"], catalog),
                    "window": result["window"],
                }
            )
        finally:
            saved_round_lock.release()

    @app.delete("/api/saved-round")
    def delete_saved_round() -> JSONResponse:
        if not saved_round_lock.acquire(blocking=False):
            return JSONResponse(
                status_code=409,
                content={"error": SAVED_ROUND_BUSY_MESSAGE},
            )
        try:
            try:
                active_saved_round_path.unlink()
                cleared = True
            except FileNotFoundError:
                cleared = False
            except OSError:
                return JSONResponse(
                    status_code=500,
                    content={
                        "error": "saved_round.json could not be removed. Check file or directory permissions and try again."
                    },
                )
            return JSONResponse(
                content={
                    "saved": False,
                    "round": None,
                    "error": None,
                    "cleared": cleared,
                }
            )
        finally:
            saved_round_lock.release()

    @app.post("/api/saved-round/recheck")
    def post_recheck_saved_round() -> JSONResponse:
        if not saved_round_lock.acquire(blocking=False):
            return JSONResponse(
                status_code=409,
                content={"error": SAVED_ROUND_BUSY_MESSAGE},
            )
        try:
            try:
                catalog = load_courses(active_courses_path)
            except (OSError, ValueError):
                return JSONResponse(
                    status_code=500,
                    content={"error": "Could not load the course catalog."},
                )

            result = recheck_saved_round(
                saved_round_path=active_saved_round_path,
                catalog=catalog,
                fetch_fn=active_fetch,
            )
            status = result.get("status")
            if status == "no_saved_round":
                if not active_saved_round_path.exists():
                    return JSONResponse(
                        status_code=404,
                        content={"status": status, "error": "No saved round found yet."},
                    )
                return JSONResponse(
                    status_code=400,
                    content={
                        "status": status,
                        "error": _sanitize_saved_round_error(str(result.get("error", ""))),
                    },
                )
            if status == "forecast_unavailable":
                return JSONResponse(
                    status_code=502,
                    content={
                        "status": status,
                        "course": result.get("course"),
                        "course_id": result.get("course_id"),
                        "date": result.get("date"),
                        "start_time": result.get("start_time"),
                        "end_time": result.get("end_time"),
                        "holes": result.get("holes"),
                        "finish_by": result.get("finish_by"),
                        "error": "Unable to fetch forecast data right now. Recheck is inconclusive.",
                    },
                )
            return JSONResponse(content=result)
        finally:
            saved_round_lock.release()

    @app.post("/api/ask")
    def post_ask(payload: AskRequest) -> JSONResponse:
        prompt = payload.prompt.strip()
        if not prompt:
            return JSONResponse(
                status_code=400,
                content={"error": "Enter a question for the assistant, or use the forecast form above."},
            )
        if len(prompt) > MAX_PROMPT_LENGTH:
            return JSONResponse(
                status_code=400,
                content={"error": f"Keep your question under {MAX_PROMPT_LENGTH} characters."},
            )

        if not ask_lock.acquire(blocking=False):
            return JSONResponse(
                status_code=409,
                content={"error": ASK_BUSY_MESSAGE},
            )

        def _run_guarded_ask() -> dict[str, Any]:
            try:
                return active_ask(
                    prompt,
                    model_id=active_ollama_model,
                    host=active_ollama_host,
                )
            finally:
                ask_lock.release()

        executor = ThreadPoolExecutor(max_workers=1)
        try:
            future = executor.submit(_run_guarded_ask)
        except Exception:
            ask_lock.release()
            executor.shutdown(wait=False)
            return JSONResponse(
                status_code=500,
                content={"error": "Could not start the local assistant request."},
            )

        try:
            agent_output = future.result(timeout=active_ask_timeout)
        except FuturesTimeoutError:
            executor.shutdown(wait=False, cancel_futures=True)
            return JSONResponse(
                status_code=504,
                content={
                    "error": (
                        "The local assistant timed out. Wait a moment for it to finish, "
                        "or use Check weather (it works without Ollama)."
                    )
                },
            )
        except Exception as exc:
            executor.shutdown(wait=False, cancel_futures=True)
            if _is_ollama_unavailable_error(exc):
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": (
                            "Local Ollama assistant is unavailable. Make sure Ollama is running with the "
                            "configured model, or use the forecast form above (it works without Ollama)."
                        )
                    },
                )
            return JSONResponse(
                status_code=502,
                content={
                    "error": (
                        "The assistant could not complete that request. Try rephrasing, or use the "
                        "forecast form above."
                    )
                },
            )
        else:
            executor.shutdown(wait=False)

        captured_fav = agent_output.get("last_favorites_result")
        captured_tool = agent_output.get("last_tool_result")
        captured = captured_fav if captured_fav is not None else captured_tool
        response_text = str(agent_output.get("response_text") or "").strip()

        if captured is None:
            return JSONResponse(
                content={
                    "mode": "ask_reply",
                    "status": "no_tool_result",
                    "message": (
                        response_text
                        or "No forecast was checked. Ask about a course and date, or use the forecast form above."
                    ),
                    "booking_links": [],
                }
            )

        if "error" in captured and "status" not in captured:
            raw_err = str(captured["error"])
            if _is_forecast_service_error(raw_err):
                return JSONResponse(
                    status_code=502,
                    content={"error": "Unable to fetch forecast data right now. Please try again shortly."},
                )
            if "favorites.json" in raw_err or "Favorites file" in raw_err:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": (
                            "Favorites are not configured or could not be validated. "
                            "Fix favorites.json or select courses manually in the form above."
                        )
                    },
                )
            return JSONResponse(status_code=400, content={"error": raw_err})

        try:
            catalog = load_courses(active_courses_path)
        except (OSError, ValueError):
            return JSONResponse(
                status_code=500,
                content={"error": "Could not load the course catalog."},
            )

        is_comparison = "ranked_courses" in captured or captured_fav is not None
        result = _sanitize_forecast_failures(captured)
        return JSONResponse(
            content={
                "mode": "comparison" if is_comparison else "single",
                "is_favorites": captured_fav is not None,
                **result,
                "booking_links": enrich_booking_links(captured, catalog=catalog),
            }
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": "An unexpected error occurred while processing the request."},
        )

    return app


app = create_app()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local Golf Weather Assistant web UI.")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Loopback host (default: {DEFAULT_HOST}).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Local port (default: {DEFAULT_PORT}).")
    args = parser.parse_args(argv)

    if args.host not in LOCAL_BIND_HOSTS:
        print(
            f"Error: refusing non-loopback bind host {args.host!r}; "
            f"use one of {sorted(LOCAL_BIND_HOSTS)}.",
        )
        return 1

    print(f"Golf Weather Assistant running at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
