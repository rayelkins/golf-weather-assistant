# AGENTS.md

Guidance for Antigravity and other coding agents working in `golf-weather-assistant`.

## Agent Rules

- **Offline tests by default**: run `python3 -m unittest discover -s tests -v` without live network calls.
- **Ask first**: ask before installing dependencies or making network calls (including live Open-Meteo requests or Ollama pulls).
- **Minimal runtime agent tools**: never add a generic browser, shell, or URL-fetch tool to `agent.py`. The runtime agent must expose only `get_golf_weather(course, date)` and `compare_golf_weather(courses, date)`.
- **Boundary clarity**: Antigravity's review-oriented permissions and sandbox govern the coding agent during development—they do **not** enforce the outbound network policy of the Python app when run separately. If strict "nothing else on the internet" guarantees are required even if a dependency misbehaves, enforce egress rules externally (e.g., firewall, container network policy, or proxy allowlist).

## Ponytail: smallest correct change

- Read the relevant code and tests before proposing edits.
- Reuse existing code and prefer the Python standard library when it meets the requirement. Ask before adding a dependency.
- Keep ranking as plain Python until offline fixture tests pass. Add the Open-Meteo client next, then the Strands/Ollama layer.
- Do not trade away readable code, validation, error handling, or tests to reduce line count. Keep precipitation timing and missing-data behavior explicit.
- Keep development tests offline by default. The runtime may use local Ollama and the fixed Open-Meteo forecast endpoint; ask before adding any other network destination or running an unrelated network command.
- Run `python -m unittest discover -s tests -v`. Report what passed and what was not tested.

### Upstream Ponytail rules (compact)

- **Ladder**: stop at the first rung that holds — (1) YAGNI: skip speculative needs, (2) standard library, (3) native platform feature, (4) already-installed dependency, (5) one line, (6) minimum code that works.
- **No bloat**: no unrequested abstractions (single-impl interfaces, factories for one product, config for constants), no scaffolding "for later", deletion over addition, boring over clever, fewest files and shortest working diff.
- **Intent & edges**: when two stdlib options are the same size, pick the one correct on edge cases. Mark deliberate simplifications with a `# ponytail:` comment naming any ceiling and upgrade path.
- **Never simplify away**: input validation at trust boundaries, error handling that prevents data loss, security measures, accessibility basics, or anything explicitly requested.
- **Keep checks minimal**: non-trivial logic leaves a focused runnable check behind (e.g., `tests/test_ranking.py`).

## Layout

- `courses.json` — Course catalog mapping names and `aliases` to verified coordinates (`id`, `name`, `aliases`, `location`, `latitude`, `longitude`, `timezone`, `verified`).
- `weather.py` — Weather data loader owning the hard-coded HTTPS Open-Meteo endpoint, redirect rejection, response validation, and error handling.
- `ranking.py` — Pure scoring and ranking logic for golf playability across hourly forecast windows.
- `agent.py` — Thin Strands + Ollama layer explicitly configured for local Ollama and exposing only `get_golf_weather(course, date)` and `compare_golf_weather(courses, date)` (never a URL).
- `tests/fixtures/forecast_sample.json` — Sample forecast fixture matching the schema returned by `weather.py`.
- `tests/test_ranking.py` — Offline unit tests for `ranking.py`, `weather.py`, and the `agent.py` tool.

## Conventions

- **Standard library core**: keep `weather.py` and `ranking.py` free of third-party dependencies. Only `agent.py` uses Strands + Ollama (loaded gracefully).
- **Pure ranking logic**: keep `ranking.py` free of network and filesystem I/O so it remains deterministic and easy to test.
- **Fixed forecast endpoint**: `weather.py` must use the hard-coded `https://api.open-meteo.com/v1/forecast` URL, pass coordinates and dates as query parameters, and reject HTTP redirects.
- **Explicit local model**: `agent.py` must configure Strands explicitly with `OllamaModel` pointed at a local Ollama host rather than leaving provider selection implicit.
- **Data contract**: hourly entries use ISO-8601 `time` strings along with `temperature_f`, `wind_mph`, `precip_prob` (0–100), and `precip_in`.
- **Offline tests**: tests must not hit live network endpoints; use `tests/fixtures/forecast_sample.json` and mocks.

## Commands

Run offline tests:

```bash
python3 -m unittest discover -s tests -v
```

Run the Strands + Ollama agent (requires local Ollama):

```bash
python3 agent.py "When should I play Pebble Beach on 2026-12-30?"
```
