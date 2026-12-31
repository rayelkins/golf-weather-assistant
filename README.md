# Golf Weather Assistant

Find weather-friendly playing windows for 9 or 18 holes, compare your favorite courses, and recheck a saved round before you head out.

Web app demo (~2 minutes)

Watch the app find a playing window, save and recheck it, edit favorites, and compare favorites with both qualifying and fallback results.



https://github.com/user-attachments/assets/577b5e79-80f9-450a-a11d-11d044b00105

Recorded locally with sample forecasts. The demo does not show live tee-time availability.#

**When’s the best time to play, and which course has the better weather?**

Ask Golf Weather Assistant about one course or compare up to three. It checks the forecast for your entire 9- or 18-hole round, looking for less rain, calmer winds, and clearer skies. Tell it when you need to finish, and it’ll only show windows that fit. If none meet your weather preferences, it explains why instead of calling a bad window a good one.

Try it:

> “Compare Willowbrook and Balboa Park for nine holes this Saturday. I need to finish by 4 p.m.”

## How it works

Covers public golf courses in San Diego County—plus Pebble Beach Golf Links, TPC Scottsdale (Stadium), and Bandon Dunes—and ranks playable tee-time windows (default: 18 holes, estimated 4-hour rounds) using the Python standard library and the free Open-Meteo API, with a thin Strands + local Ollama agent layer.

## Features

- **Single-course forecasts** (`get_golf_weather`): finds the best weather window for a named course (or alias) on a target date.
- **Up to three-course comparisons** (`compare_golf_weather`): resolves the date once in `America/Los_Angeles`, deduplicates aliases by canonical course ID, rejects more than 3 unique courses before fetching, and orders results deterministically in Python—never in the model.
- **9-hole & 18-hole planning & finish-by cutoff**: defaults to 18 holes (estimated 4 hours, `07:00`–`18:00`), with optional `holes` (`9` for an estimated 2-hour round or `18` for an estimated 4-hour round) and same-day San Diego local `finish_by` cutoffs (minute-precision forms like `"4 p.m."`, `"4:30 PM"`, or `"16:00"`). Ambiguous or invalid values (such as `"by 4"`, `"16"`, or `"before dark"`) are rejected before any forecast request. Applied consistently in both tools.
- **Explicit weather thresholds & fallbacks**:
  - Default round limits: `0.0 in` precipitation (with precipitation aligned to the preceding hour `(T-1h, T]`), `<= 20%` rain probability, `<= 15 mph` average sustained wind, and `<= 22 mph` peak gusts.
  - Strict ranking order shared by single-course and comparison flows (`window_rank_key`): total precipitation, max precipitation probability, peak wind gusts, average wind, average cloud cover, then earliest start time.
  - Qualifying windows always beat fallbacks. Exact ties are reported explicitly instead of picking a winner. Unqualified fallbacks are labeled clearly; trace rain (`<0.01 in`) is never rounded to `0.00 in`.
  - Favorites comparisons (`format_favorites_comparison`) and single-course fallback results (`format_single_course_fallback`) are rendered deterministically in Python rather than using model paraphrase. Single-course fallbacks explicitly distinguish finishing before or fitting the requested cutoff from missing weather preferences (and omit cutoff wording when no cutoff was supplied).
  - Schedule conflicts (no hourly tee-off window fits the estimated duration and cutoff), unresolved courses, forecast failures, and insufficient data are reported separately rather than ranked as bad weather or weather fallbacks.
  - Recommendations are scoped strictly to successfully checked courses and never imply tee times are available to book.
- **Verified booking links (optional)**:
  - Catalog entries in `courses.json` may include an optional, manually verified `booking_url`. Python validates format only (`validate_booking_url`: absolute HTTPS URL with a host, no whitespace/control characters, and no embedded credentials). Format validation is not proof of ownership.
  - Links are keyed strictly by canonical `course_id` from the structured tool result (never by passing `booking_url` to the model or string-matching model output or display names), so similarly named courses such as `balboa-park-golf-course` and `balboa-park-9-hole-course` cannot be mixed up.
  - Python appends a labeled `"Check tee-time availability"` section only for courses shown with a weather window. Missing or invalid URLs are silently omitted without affecting the weather result. For unqualified fallbacks, links are marked as checking availability only, not a recommendation to book.
  - The app never visits, scrapes, checks availability on, redirects to, or books through any booking URL.
- **Minimal, local-first boundaries**:
  - Only two read-only runtime tools are exposed: `get_golf_weather` and `compare_golf_weather` (no browser, shell, or generic URL-fetch tools).
  - Inference runs explicitly against a local Ollama host (`localhost`, `127.0.0.1`, or `::1`).
  - Forecasts come only from the hard-coded `https://api.open-meteo.com/v1/forecast` endpoint with TLS verification, HTTP redirect rejection, and response/unit validation.

## Project Structure

```text
golf-weather-assistant/
├── AGENTS.md
├── README.md
├── .gitignore
├── requirements.txt
├── requirements-web.txt
├── courses.json      # Course catalog (coordinates, aliases, optional booking_url)
├── weather.py        # Open-Meteo HTTPS client, redirect rejection, validation, booking URL format check
├── ranking.py        # Pure-Python scoring, round ranking, and comparison logic
├── agent.py          # Thin Strands + local Ollama CLI, shared request-scoped helpers, and the two tools
├── web.py            # Local-only FastAPI app (127.0.0.1) serving the form UI, /api/forecast, and /api/ask
├── static/           # Plain HTML, CSS, and JS (no build step, CDN, or external fonts)
└── tests/
    ├── fixtures/
    │   ├── favorites_comparison_sample.json
    │   └── forecast_sample.json
    ├── test_ranking.py
    └── test_web.py
```

## Setup

Requires **Python 3.10+** (macOS built-in Python 3.9 is too old for `strands-agents`). `weather.py` and `ranking.py` use only the Python standard library; `requirements.txt` covers only the optional agent layer.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Make sure the local Ollama server is running and the configured model tag is available (default: `qwen3:4b`):

```bash
ollama list
```

## Usage

Single-course forecast:

```bash
python agent.py "What is the best weather window for an 18-hole round at Torrey Pines South this Saturday?"
```

Compare up to three courses on the same date:

```bash
python agent.py "Compare Torrey Pines South, Willowbrook, and Balboa Park for this Saturday. Where is the weather best for an 18-hole round?"
```

Specify 9-hole or 18-hole planning and a finish-by cutoff:

```bash
python agent.py "Compare Willowbrook and Balboa Park for nine holes this Saturday. I need to finish by 4 p.m."
```

## Favorites

Save 1 to 3 distinct canonical course IDs from `courses.json` in a local `favorites.json` file in the project root (ignored by Git):

```json
[
  "<course-id-1>",
  "<course-id-2>"
]
```

Then ask the agent to compare your favorites without naming them:

```bash
python agent.py "Which of my favorite courses has the best weather for nine holes this Saturday? I need to finish by 4 p.m."
```

When asked for your favorites, the agent passes `courses=['favorites']` to `compare_golf_weather`, and Python loads and validates `favorites.json` before making any forecast requests. Missing, empty, malformed, over-limit (more than 3), duplicate, or unknown IDs (including display names or aliases instead of exact canonical `id` values) return an actionable error with zero forecast requests. Nothing is silently truncated or substituted. Python renders favorites comparisons deterministically via `format_favorites_comparison` (including any applicable booking links) instead of printing model paraphrase.

Pass `--debug` to print raw tool inputs and outputs to stderr so you can verify tool calls against the final answer:

```bash
python agent.py --debug "Compare Willowbrook and Balboa Park for nine holes this Saturday. I need to finish by 4 p.m."
```

Supported date formats (resolved in `America/Los_Angeles`): `YYYY-MM-DD`, `today`, `tomorrow`, `<weekday>`, and `this <weekday>`. Ambiguous phrases like `next Saturday` prompt for an explicit `YYYY-MM-DD` date.

Override the model or host with `--model` / `--host` (or `OLLAMA_MODEL` / `OLLAMA_HOST`).

Customize the course catalog by editing `courses.json` (currently 73 courses: 70 in San Diego County, plus Pebble Beach Golf Links in Pebble Beach, CA; TPC Scottsdale (Stadium) in Scottsdale, AZ; and Bandon Dunes in Bandon, OR — 72 verified, 1 unverified: `salt-creek-golf-club`).

## Saved Round Recheck (CLI-Only)

Save one qualifying round locally to `saved_round.json` (ignored by Git, no Ollama required):

```bash
python agent.py --save-round --course "Torrey Pines South" --date 2026-12-30
```

Optional flags: `--holes 9|18` (default `18`), `--finish-by "4 p.m."`, and `--start-time 10:00` (exact hour in `HH:MM`). Only a qualifying window is written; failed saves leave any existing `saved_round.json` unchanged.

Later, manually recheck that exact saved window against fresh Open-Meteo data and the saved preferences (no Ollama, no re-ranking, no alternative window substituted):

```bash
python agent.py --recheck
```

Exit codes: `0` for completed checks (**still qualifies** or **no longer qualifies**); `1` for missing/invalid `saved_round.json` or unavailable/incomplete forecasts. Missing or `null` API values for precipitation amount, precipitation probability, wind speed, gusts, or cloud cover are never treated as qualifying weather.

## Local Web UI

Start a local, form-first scorecard UI bound to `127.0.0.1:8000` (non-loopback bind hosts are rejected).

- **Forecast form (`POST /api/forecast`)**: works **without Ollama**. Requires internet access to `https://api.open-meteo.com/v1/forecast` for live forecasts.
- **Ask the assistant (`POST /api/ask`, experimental)**: optional plain-language field separate from the form. Requires **local Ollama** running with the configured model (default: `qwen3:4b`, overridable via `OLLAMA_HOST` / `OLLAMA_MODEL`) **and** internet access to Open-Meteo. Local inference can be slow and can time out (default `90s`, configurable via `ASK_TIMEOUT_SECONDS`). Only one Ask worker runs at a time per server process; overlapping requests return HTTP `409` while the previous worker finishes, and the forecast form stays usable.
- **Time zone**: dates, tee-time hours (`07:00`–`18:00`), and `finish_by` cutoffs are evaluated in **`America/Los_Angeles` (Pacific time)** for **all** courses in the catalog, including courses outside California (such as Scottsdale and Bandon Dunes).
- **Booking links**: labeled neutrally as **Open tee-time page** so shared municipal pages are not presented as direct tee sheets. Links are never fetched or preflighted by the app.

Tested web dependencies (Python `3.12.10` on macOS): `fastapi==0.170.8`, `uvicorn==0.58.0`.

### Fresh-clone setup (macOS / Linux)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-web.txt

# Start the local web UI
python web.py
# Open http://127.0.0.1:8000 in your browser (Ctrl+C to stop)

# Or run the original CLI unchanged
python agent.py "Compare Willowbrook and Balboa Park for nine holes this Saturday. I need to finish by 4 p.m."
```

Optional Ollama setup for **Ask the assistant** (and the CLI):

```bash
ollama serve
ollama pull qwen3:4b
ollama list
```

### Fresh-clone setup (Windows PowerShell — documented, unverified)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-web.txt

# Start the local web UI
python web.py
# Open http://127.0.0.1:8000 in your browser (Ctrl+C to stop)

# Or run the original CLI unchanged
python agent.py "Compare Willowbrook and Balboa Park for nine holes this Saturday. I need to finish by 4 p.m."
```

Optional Ollama setup for **Ask the assistant** (and the CLI):

```powershell
ollama serve
ollama pull qwen3:4b
ollama list
```

Platform verification status:
- **Tested**: macOS (Python `3.12.10` in `.venv`).
- **Documented, not verified in this environment**: Linux, Windows PowerShell.

## Tests

Run offline unit tests (no network calls):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Note: Antigravity's development sandbox does not enforce outbound network rules for the Python app when run standalone. If strict egress restrictions are required at runtime, enforce them externally (firewall, container network policy, or proxy allowlist).
