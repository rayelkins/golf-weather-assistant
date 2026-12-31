# Golf Weather Assistant

Ranks golf courses and upcoming 4-hour tee-time windows by forecast playability using the Python standard library and the free Open-Meteo API, with a thin Strands + local Ollama agent layer.

## Project Structure

```text
golf-weather-assistant/
├── AGENTS.md
├── README.md
├── .gitignore
├── requirements.txt
├── courses.json
├── weather.py
├── ranking.py
├── agent.py
└── tests/
    ├── fixtures/
    │   └── forecast_sample.json
    └── test_ranking.py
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

Run the Strands + Ollama agent:

```bash
python agent.py "What is the best weather window for an 18-hole round at Torrey Pines South this Saturday?"
```

Pass `--debug` to print the raw `get_golf_weather` input and output to stderr so you can verify tool calls against the final answer:

```bash
python agent.py --debug "What is the best weather window for an 18-hole round at Torrey Pines South this Saturday?"
```

Override the model or host with `--model` / `--host` (or `OLLAMA_MODEL` / `OLLAMA_HOST`).

Customize the course catalog by editing `courses.json` (currently 73 courses: 72 verified, 1 unverified: `salt-creek-golf-club`).

## Tests

Run offline unit tests (no network calls):

```bash
python3 -m unittest discover -s tests -v
```
