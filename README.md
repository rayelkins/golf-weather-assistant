# Golf Weather Assistant

Find weather-friendly playing windows for 9 or 18 holes, compare up to three courses, manage favorites, and recheck a saved round before heading out. It runs as a local FastAPI web app or CLI and works **with or without AI**—the structured forecast form, favorites, and saved-round rechecks need no LLM.

The core engineering decision is **where the model stops**: an optional local LLM (`qwen3:4b` via Strands + Ollama) interprets natural-language prompts and calls two read-only tools, while deterministic Python owns date/cutoff parsing, Open-Meteo validation, weather ranking, tie/fallback reporting, saved-round rechecks, and booking links.

Example prompt (CLI or experimental web Ask box):

> "Compare Willowbrook and Balboa Park for nine holes this Saturday. I need to finish by 4 p.m."

## Recorded Demo (~1 minutes)







https://github.com/user-attachments/assets/391a5713-8a87-4c0e-a6f2-563e04bafaa2







*Recorded locally with sample forecasts. The demo does not show live tee-time availability.*

The recording walks through finding a playing window, saving and rechecking it, editing favorites, and comparing favorites with both qualifying and fallback results.

## How It Works

```mermaid
flowchart LR
  UI["Web UI (static HTML / CSS / JS)"] -->|"POST /api/forecast (no AI)"| Core["agent.py shared helpers"]
  UI -->|"POST /api/ask (optional AI)"| Agent["Strands Agent (qwen3:4b, loopback Ollama)"]
  CLI["CLI (agent.py)"] -->|"save-round / recheck (no AI)"| Core
  CLI -->|"Natural-language prompt"| Agent
  Agent -->|"2 read-only tools"| Core
  Core --> Rank["ranking.py (pure-Python scoring)"]
  Core --> Weather["weather.py (HTTPS client + validation)"]
  Weather -->|"No redirects"| OM["api.open-meteo.com/v1/forecast"]
```

- **Two paths, one engine:** The web forecast form (`POST /api/forecast`), saved-round endpoints, CLI `--save-round` / `--recheck`, and the Strands + Ollama tools (`get_golf_weather`, `compare_golf_weather`) all route through the same Python helpers in [`agent.py`](agent.py), [`weather.py`](weather.py), and [`ranking.py`](ranking.py).
- **Course catalog:** [`courses.json`](courses.json) holds **73 courses**—70 in San Diego County plus Pebble Beach Golf Links (`Pebble Beach, CA`), TPC Scottsdale (Stadium) (`Scottsdale, AZ`), and Bandon Dunes (`Bandon, OR`). **72** are marked `verified: true` (`salt-creek-golf-club` is unverified), and **56** include an optional `booking_url`.
- **Standard-library core:** [`weather.py`](weather.py) and [`ranking.py`](ranking.py) have zero third-party dependencies. `strands-agents` + `ollama` are only needed for natural-language prompts, and `fastapi` + `uvicorn` are only needed for [`web.py`](web.py).
- **Local state:** Favorites (`favorites.json`) and the saved round (`saved_round.json`) live in the project root and are ignored by Git. Both can be managed from the web UI or CLI.

## Engineering Decisions & Tradeoffs

### Model vs. application boundaries

- **What the model interprets:** Course names or aliases (or `"favorites"` when the user asks for their saved favorites), the date phrase (`YYYY-MM-DD`, `today`, `tomorrow`, `<weekday>`, or `this <weekday>`), optional hole count (`9` or `18`), and optional `finish_by` cutoff.
- **What Python validates and controls:**
  - **Input validation before fetching:** Rejects ambiguous dates (like `next Saturday`), ambiguous cutoffs (like `by 4` or `before dark`), invalid hole counts, duplicates (by canonical `id`), and comparisons with more than 3 unique courses before calling Open-Meteo.
  - **Fixed forecast endpoint & strict validation:** [`weather.py`](weather.py) calls only the hard-coded `https://api.open-meteo.com/v1/forecast` URL, rejects all HTTP redirects, verifies `America/Los_Angeles` timezone and `mph`/`inch` units, and checks ISO-8601 timestamps.
  - **Explicit round ranking:** [`ranking.py`](ranking.py) evaluates complete hourly windows (`07:00`–`18:00`, 2 hours for 9 holes, 4 hours for 18 holes) against default limits (`0.0 in` rain, `<= 20%` rain probability, `<= 15 mph` avg wind, `<= 22 mph` peak gusts) and aligns hourly precipitation to the preceding hour `(T-1h, T]`. Ranking order (`window_rank_key`) is strictly: total rain, max rain probability, peak gusts, avg wind, avg cloud cover, then earliest start time.
  - **Deterministic wording for critical results:** Favorites comparisons (`format_favorites_comparison`) and single-course fallbacks (`format_single_course_fallback`) are rendered directly in Python instead of using model paraphrase. Exact ties are reported as `tie` with no picked winner.
  - **Canonical booking links:** `booking_url` is never passed to the model. Python validates URL format (`validate_booking_url`: absolute `https`, host present, no whitespace/control chars or embedded credentials) and attaches links by canonical `course_id`, so similarly named courses like `balboa-park-golf-course` and `balboa-park-9-hole-course` cannot be mixed up.

### Key tradeoffs

- **Minimal runtime permissions vs. convenience:** The agent exposes only two read-only tools (`get_golf_weather`, `compare_golf_weather`) and refuses non-loopback Ollama hosts (`localhost`, `127.0.0.1`, `::1`). [`web.py`](web.py) refuses non-loopback bind hosts. Booking links are never fetched or preflighted, so the app cannot check for broken links or live tee-time availability.
- **Explicit fallbacks vs. always recommending a window:** When no window qualifies, the app never relaxes thresholds or treats missing/`null` API values as `0`. It separates `fallback` (best complete disqualified window, labeled unqualified with reasons and trace rain `<0.01 in` preserved), `schedule_conflict` (no hourly tee-off fits the estimated duration and cutoff), and `insufficient_data` (missing hours or required fields).
- **Single timezone for comparisons:** Evaluating every course in `America/Los_Angeles` keeps cross-course cutoffs simple, at the cost of applying Pacific time even to courses outside California (such as `tpc-scottsdale`, whose catalog entry specifies `America/Phoenix`).

### Fallback behavior (actual)

- **Weather fallback:** When no complete round meets thresholds, single-course and comparison flows return `status: "fallback"` with the best complete disqualified window clearly marked unqualified and the specific thresholds it missed.
- **No-AI fallback:** The web forecast form (`POST /api/forecast`), favorites editor (`PUT /api/favorites`), saved-round panel, and CLI `--save-round` / `--recheck` do not depend on Ollama. If Ollama is stopped or unreachable, `POST /api/ask` returns HTTP `503` (or `504` on timeout after `ASK_TIMEOUT_SECONDS`, default `90s`, and `409` if another Ask request is already running) while the rest of the app stays usable.

## Setup & Running Locally

Requires **Python 3.10+** (verified on **Python 3.12.10** on macOS in `.venv`).

### macOS / Linux *(Linux documented, not verified here)*

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-web.txt
```

Start the local web UI (binds to `127.0.0.1:8000` only):

```bash
python web.py
# Open http://127.0.0.1:8000 (Ctrl+C to stop)
```

Optional local Ollama setup for the CLI agent and **Ask the assistant** (default model: `qwen3:4b`):

```bash
ollama serve
ollama pull qwen3:4b
ollama list
```

### Windows PowerShell *(documented, not verified here)*

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-web.txt
python web.py
```

Tested dependency versions in `.venv` (macOS, Python `3.12.10`): `fastapi==0.170.8`, `uvicorn==0.58.0`, `strands-agents==1.71.0`, `ollama==0.6.5`.

### Configuration

- `OLLAMA_HOST` / `--host` (agent): local Ollama URL (default `http://localhost:11434`; must be `localhost`, `127.0.0.1`, or `::1`).
- `OLLAMA_MODEL` / `--model` (agent): Ollama model tag (default `qwen3:4b`).
- `ASK_TIMEOUT_SECONDS` (web): timeout for `POST /api/ask` (default `90.0`).
- `web.py --host` / `--port`: loopback bind host (default `127.0.0.1`) and port (default `8000`).

## CLI Usage

```bash
# Single course
python agent.py "What is the best weather window for an 18-hole round at Torrey Pines South this Saturday?"

# Compare up to 3 courses with a 9-hole duration and finish-by cutoff
python agent.py "Compare Willowbrook and Balboa Park for nine holes this Saturday. I need to finish by 4 p.m."

# Compare saved favorites (from favorites.json)
python agent.py "Which of my favorite courses has the best weather for nine holes this Saturday? I need to finish by 4 p.m."

# Print raw tool inputs and outputs to stderr
python agent.py --debug "Compare Willowbrook and Balboa Park for nine holes this Saturday. I need to finish by 4 p.m."
```

`favorites.json` expects a JSON list of 1 to 3 distinct canonical `id` values from [`courses.json`](courses.json):

```json
[
  "torrey-pines-south",
  "balboa-park-golf-course"
]
```

### Saved round & recheck (CLI or web UI)

Save one qualifying round locally to `saved_round.json` (no Ollama required; failed saves leave any existing file untouched):

```bash
python agent.py --save-round --course "Torrey Pines South" --date 2026-12-30 --holes 18 --start-time 10:00
```

Recheck that exact saved window against fresh Open-Meteo data (no Ollama, no re-ranking, no alternative window substituted):

```bash
python agent.py --recheck
```

Exit codes: `0` when the check completes (`still_qualifies` or `no_longer_qualifies`); `1` for missing/invalid `saved_round.json` or unavailable/incomplete forecasts.

## API Summary

| Endpoint | Purpose |
| :--- | :--- |
| `GET /` | Serves the scorecard UI ([`static/index.html`](static/index.html)) |
| `GET /api/courses` | Returns course catalog, default thresholds, and `favorites.json` status |
| `PUT /api/favorites` | Validates and atomically writes 1–3 canonical course IDs to `favorites.json` (`409` if busy) |
| `POST /api/forecast` | Deterministic forecast/comparison without Ollama (`mode`: `"courses"` or `"favorites"`) |
| `GET /api/saved-round` | Returns the validated `saved_round.json` status without leaking local paths |
| `POST /api/saved-round` | Saves a single qualifying round window (`extra="forbid"`, `409` if busy) |
| `DELETE /api/saved-round` | Removes `saved_round.json` (`409` if busy) |
| `POST /api/saved-round/recheck` | Rechecks the exact saved window against fresh forecasts and reports metric changes |
| `POST /api/ask` | Experimental single-flight Strands + local Ollama turn (`503` unavailable, `504` timeout, `409` busy) |

## Automated Tests

Run the offline test suite (no network calls or Ollama required):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Verified result: **92 tests passed** (`56` in [`tests/test_ranking.py`](tests/test_ranking.py), `36` in [`tests/test_web.py`](tests/test_web.py)) in ~0.6s using fixtures in [`tests/fixtures/`](tests/fixtures/) and mocks.

## Project Structure

```text
golf-weather-assistant/
├── courses.json          # 73-course catalog (coordinates, aliases, optional booking_url)
├── weather.py            # Fixed Open-Meteo HTTPS client, redirect rejection, validation
├── ranking.py            # Pure-Python playability scoring, round ranking, comparison
├── agent.py              # CLI, shared request helpers, saved round, favorites, 2 tools
├── web.py                # Loopback-only FastAPI app and JSON API
├── static/               # Plain HTML, CSS, and vanilla JS (no build step or CDN)
├── requirements.txt      # Optional agent deps (strands-agents, ollama)
├── requirements-web.txt  # Optional web deps (fastapi, uvicorn)
├── docs/images/          # Banner image asset
└── tests/                # Offline unittest suite + JSON fixtures
```

## Known Limitations

- **Single timezone:** All dates, tee-time hours (`07:00`–`18:00`), and `finish_by` cutoffs are evaluated in `America/Los_Angeles` (Pacific time), including for `tpc-scottsdale` (`America/Phoenix` in [`courses.json`](courses.json)).
- **No live tee-time availability:** Booking links are manually maintained, format-validated only (not ownership-verified), and never visited or scraped by the app. **17 of 73** courses have no `booking_url`.
- **Unverified catalog entry:** `salt-creek-golf-club` is marked `verified: false` in [`courses.json`](courses.json).
- **Experimental Ask path:** `POST /api/ask` runs one worker at a time per server process (returning HTTP `409` on overlap), depends on local Ollama, and can be slow or time out (`90s` default).
- **Network boundary scope:** Development sandbox rules do not enforce outbound network policy for the Python app when run standalone. If strict egress restrictions are required at runtime, enforce them externally (firewall, container network policy, or proxy allowlist).
- **Not verified in this update:** Live Open-Meteo requests, live Ollama inference, Windows PowerShell setup, and visual playback of the GitHub-hosted demo video.
