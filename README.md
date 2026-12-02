# Weather-aware trip planner

A Python demonstration for a Medium article: check a small weather dataset through
**MCP**, fetch missing dates from an online tool, and then ask a **Hugging Face**
model to build a timed city itinerary. **LangGraph** owns the workflow;
**LangChain** connects MCP tools and the model.

The model is invoked **after all weather lookups finish**. Inputs are structured
CLI arguments, so interpreting the request does not require an earlier LLM call.

## Quick start

Python 3.11+ is required. The default planner is local Qwen. Run these commands
from the project directory after completing the local model setup below.

### Phoenix and online city lookup

Phoenix has no synthetic weather records. Online mode resolves the city and
fetches its forecast from Open-Meteo. Qwen proposes attractions from its own
knowledge.

```powershell
.\.venv\Scripts\python.exe -m trip_planner --city "Phoenix, Arizona" --start 2026-12-05 --planner local --output outputs/phoenix
```

Choose dates within the forecast window when using this example later. For a
quick run without model generation, replace `--planner local` with `--planner template`.
Do not use `--demo` or `--weather fixtures` when expecting live weather.

Use the weather-only flag to skip planning:

```powershell
.\.venv\Scripts\python.exe -m trip_planner --city "Austin, Texas" --start 2026-12-05 --weather-only --output outputs/austin-weather
```

The local MCP tool returns `not_found` when a city or date has no local weather.
The online weather tool then invokes the LangChain `lookup_city_online` tool
(`geocoding.py`) to obtain coordinates and timezone from Open-Meteo. Ambiguous
names produce a list of matches and require a state or country; no first match
is silently selected. City-search failures stop the request with an explanation.
Offline fixtures never invoke city search.

The itinerary labels model-suggested names and venue settings as unverified.
Weather-only exports include `itinerary: null` and skip model inference.

Open-Meteo's public geocoding and weather endpoints need **no API key** for
non-commercial use. The free API is rate-limited; commercial hosted use requires
a subscription. See [current pricing and terms](https://open-meteo.com/en/pricing)
and [geocoding documentation](https://open-meteo.com/en/docs/geocoding-api).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m trip_planner --demo --output outputs/demo
```

On macOS/Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.
Activation is optional. After activating, `trip-planner --demo` is equivalent.

The offline demo uses a **real MCP subprocess connection and the real LangGraph
workflow**, but replaces the online API and LLM with explicit fixtures and a
deterministic planner. It requires no API credentials and makes no external
requests after installation. It is not presented as model-generated output.

For the default Chicago trip:

| Date | Local MCP result | Fallback |
| --- | --- | --- |
| December 5, 2026 | Found | Not called |
| December 6, 2026 | Not found | Synthetic fallback fixture |
| December 7, 2026 | Found | Not called |

The output includes the itinerary, weather source for each date, and execution
trace. `--output outputs/demo` saves both `outputs/demo.md` and `outputs/demo.json`.
Running again with the same stem overwrites those two output files.

To show missing weather, extend the demo through December 8:

```powershell
.\.venv\Scripts\python.exe -m trip_planner --demo --end 2026-12-08
```

The last day has no fixture in either source. Its indoor plan is marked
**provisional**, with no invented weather.

## Run a downloaded model locally (no API key)

The local option uses [Qwen3-4B Q4_K_M](https://huggingface.co/Qwen/Qwen3-4B-GGUF),
a roughly 2.5 GB quantized model, through `llama-cpp-python` inside Python.
It is configured for CPU inference on a 16 GB laptop; speed depends on the CPU
and available RAM. Model weights are separate data files, not Python source code.
The `models/` directory is ignored by Git. This workspace is under OneDrive, so
that service may still synchronize the weights; Git's ignore rules do not control it.

From the project directory, install the CPU wheel and download the public weights:

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: llama-cpp-python==0.3.18 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
.\.venv\Scripts\python.exe -m trip_planner.download_model
.\.venv\Scripts\python.exe -m trip_planner --planner local --weather fixtures --city Chicago --start 2026-12-05 --output outputs/local-model
```

The first download requires internet. Subsequent local inference does not use an
API key, hosted inference, or an external model server. `--weather fixtures` also
keeps weather retrieval offline. Omit that flag to fetch missing weather online.
Do **not** use `--demo` with this command: `--demo` deliberately selects the
template planner and would bypass the model.

Version 0.3.18 is pinned because the 0.3.38 Windows CPU wheel raised an illegal
instruction error on the tested Intel Core 7 150U laptop. The hosted-only lock
snapshot does not include this optional native runtime.

The downloader pins the model repository revision. Local inference only opens an
existing file and never downloads automatically. `LOCAL_MODEL_PATH` in `.env`
can point to a different location for these same Qwen3 weights. The prompt format
is Qwen3-specific; arbitrary model families are not interchangeable.

After all weather has been collected, Qwen proposes one attraction name and
setting per period from its own knowledge. A JSON grammar limits the settings to
those allowed by the weather rules. Python assigns 90-minute slots and writes the
weather explanations from the retrieved data. The schedule validator checks
the assembled plan. Names, locations, settings, and opening hours require
independent verification. Generation is
bounded by token count, but CPU inference can take minutes; it has no wall-clock
timeout. The model is unloaded when planning finishes.

LangChain still adapts the MCP tools; LangGraph still orchestrates the workflow.
Hugging Face supplies the model weights, while llama.cpp performs local inference.
This local backend does not call `ChatHuggingFace`; the hosted backend below does.

## Get a Hugging Face key (only for hosted inference)

1. Create or sign into your [Hugging Face account](https://huggingface.co/join).
2. Open [Settings > Access Tokens](https://huggingface.co/settings/tokens).
3. Create a token for this project. Prefer a fine-grained token with permission
   to call Inference Providers for hosted inference; do not grant write access
   merely to run a model.
4. Save it in your local `.env` as `HUGGINGFACEHUB_API_TOKEN`. Do not paste it into
   chat or commit it to Git.
5. Pick a chat model available through your provider, set `HF_MODEL_ID`, and check
   that your account has inference credits. A token alone does not guarantee
   model availability or free inference.

See [token documentation](https://huggingface.co/docs/hub/security-tokens) and
[the first API call guide](https://huggingface.co/docs/inference-providers/en/guides/first-api-call).
No token is required for this project's public local-model download.

## Use the hosted Hugging Face model

Copy `.env.example` to `.env` and set:

```dotenv
HUGGINGFACEHUB_API_TOKEN=your_token
HF_MODEL_ID=your_chat_capable_model_id
HF_PROVIDER=auto
```

Choose a chat-capable model currently offered by your Hugging Face Inference
Provider. Availability, credentials, and inference credits depend on that
provider. The project deliberately does not assume that a particular model is
permanently available or free. See the [Hugging Face provider catalog](https://huggingface.co/docs/inference-providers/index).

Test the model with repeatable weather first:

```powershell
.\.venv\Scripts\python.exe -m trip_planner --planner huggingface --city Chicago --start 2026-12-05 --end 2026-12-07 --weather fixtures --output outputs/hf-fixtures
```

For live weather, omit `--weather fixtures` and select dates within the provider's
forecast horizon. The following PowerShell example generates a trip starting
tomorrow in Chicago's timezone:

```powershell
$cityNow = [TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTimeOffset]::UtcNow, 'Central Standard Time')
$tripStart = $cityNow.AddDays(1).ToString('yyyy-MM-dd')
$tripEnd = $cityNow.AddDays(3).ToString('yyyy-MM-dd')
.\.venv\Scripts\python.exe -m trip_planner --planner huggingface --city Chicago --start $tripStart --end $tripEnd --output outputs/live
```

All modes still check the hardcoded local dataset first. If a requested date
matches a fixture, that date uses **synthetic** local weather and is clearly
labeled. For an entirely live run, choose dates absent from the local file or
replace its contents with `{}`. Do not present fixture weather as a real forecast.

To exercise the actual weather API without paying for model inference, use
`--planner template`. To keep the weather repeatable but use the actual LLM, use
`--weather fixtures`. `--demo` explicitly overrides both choices with offline modes.

## Architecture

```mermaid
flowchart TD
    input[City and inclusive date range] --> local[LangChain MCPAdapter calls local MCP weather tool]
    local --> found{Record found for this date?}
    found -- yes --> collect[Collect result]
    found -- not_found --> online[LangChain online weather tool]
    online --> collect
    collect --> more{More dates?}
    more -- yes --> local
    more -- no --> plan[Hugging Face model via LangChain]
    plan --> validate[Validate itinerary]
    validate --> output[Timed plan, weather provenance, execution trace]
```

| Component | Implementation |
| --- | --- |
| MCP tool | `src/trip_planner/server.py`: `get_local_weather(city, date)` |
| MCP connection | `src/trip_planner/mcp_client.py`: stdio subprocess, discovery, LangChain adaptation |
| Online tool | `src/trip_planner/weather.py`: Open-Meteo HTTP API |
| Orchestration | `src/trip_planner/workflow.py`: explicit LangGraph nodes and conditional edges |
| Model + validation | `src/trip_planner/planning.py`: `ChatHuggingFace`, JSON schema, schedule checks |
| Fixtures | `src/trip_planner/data/`: synthetic local and fallback weather |
| CLI | `src/trip_planner/cli.py`: input validation, execution, Markdown/JSON export |

This is a **workflow with an LLM planning step**. The LLM does not choose whether
to call the online tool. A `not_found` result controls that branch in code. The
graph calls the planning function once, only after collecting all requested dates.

The server remains independently reusable by other MCP clients. The application
is the MCP host; its adapter/client launches and communicates with the server.
LangChain discovers the server's tool schema; LangGraph invokes the adapted tool.
MCP standardizes that connection, not the trip-planning logic.

To start the standalone server:

```powershell
.\.venv\Scripts\python.exe -m trip_planner.server
```

It waits for MCP messages over stdin/stdout; it is not an interactive CLI. A
client configuration can use this structure with your actual absolute paths:

```json
{
  "mcpServers": {
    "local-weather": {
      "command": "C:/path/to/project/.venv/Scripts/python.exe",
      "args": ["-m", "trip_planner.server"]
    }
  }
}
```

The application launches the server automatically. No second terminal is needed.
The project uses the current `langchain.mcp.MCPAdapter` interface, which is beta;
its upstream beta warning is expected. Tested dependency versions are captured
in `requirements.lock.txt` to support reproducing this example.

The tested environment is Windows with Python 3.13. To reuse its dependency
versions in a fresh virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

The lock snapshot includes test dependencies. Other platforms can use the regular
`pip install -e ".[dev]"` installation; they have not been exercised here.

## Weather contract and decisions

Each result carries `city`, `date`, `timezone`, `status`, `source`, `data_kind`,
and weather periods. `found` requires all three periods; `not_found` is a normal
local miss. `unavailable` means no usable weather; `error` means a provider request
failed. Neither is replaced with fabricated temperatures. MCP execution failures
stop the run rather than being disguised as a local miss.

Weather uses local city time with three windows:

| Period | Hours | Summary |
| --- | --- | --- |
| Morning | 09:00–12:00 | Three hourly readings |
| Afternoon | 13:00–16:00 | Three hourly readings |
| Evening | 17:00–20:00 | Three hourly readings |

Each summary retains the highest rain probability and wind speed, total
precipitation, and the coldest temperature if below 5 C (otherwise the highest).
An incomplete period makes the whole day unavailable in this first version.

The online tool resolves coordinates and timezone once per city per run, then
selects a weather endpoint for each missing date:

- Today through today + 15 days: forecast endpoint, subject to actual availability.
- The previous four days: forecast endpoint's recent past data, labeled
  `historical_forecast`.
- Five or more days ago, back to 1940: historical reanalysis endpoint. Rain
  probability is absent; precipitation amounts are not converted into probabilities.
- Dates outside these bounds return unavailable without a weather API call.

## Itinerary constraints and limitations

The template and LLM output both pass through the same validator:

- Exactly the requested dates, with one morning, afternoon, and evening visit.
- Durations of 30–180 minutes and nonoverlapping time windows.
- Distinct attraction names within each day. Suggestions can repeat across days.
- Outdoor visits only when temperature is 5–32 C, wind is below 35 km/h,
  precipitation is below 0.5 mm, rain probability (when supplied) is below 50%,
  and the weather is not flagged severe.
- Unknown or unsuitable weather permits provisional indoor choices only.

The model can misname a venue, place it in the wrong city, or misclassify its
setting. The template planner uses generic activity placeholders. Visit times
are estimates. Check closures, ticket availability, and travel separately.
Gaps allow for meals and travel,
but feasibility still needs checking. Weather preferences are educational rules,
not safety guarantees; indoor destinations do not make travel safe in severe weather.
For missing weather, the application replaces model-written reasons with an
explicit provisional indoor explanation, preventing invented temperatures,
conditions, or safety claims for those periods. For available weather, free-text
LLM explanations are not independently fact-checked.

Invalid LLM JSON or invalid schedules fail clearly. There is no hidden substitution
of template output when Hugging Face fails. Use `--planner template` explicitly.
The CLI supports 1–7 days and uses bounded weather/model request timeouts.

## Progress logs and timings

Progress logs appear on stderr by default, while the itinerary stays on stdout.
They show the weather policy, local hit/miss routing, API source, model-suggested
attractions, model loading, each local model generation, validation,
rendering, file export, and total elapsed time. Timings use a monotonic clock;
log timestamps are UTC. Parent timings include their child steps, so do not add
them together. Failed timed steps report their elapsed time and exception type.
Logs include generated token counts when available. They exclude prompt text,
credentials, and request headers.

Save the application logs as well as the plan:

```powershell
.\.venv\Scripts\python.exe -m trip_planner --planner local --weather online --city "Phoenix, Arizona" --start 2026-12-05 --output outputs/phoenix --log-file outputs/phoenix.log
```

The log file appends across runs. Library startup warnings may still appear on
the console; the log file contains this application's progress messages.
The choice logs identify the local model as the source of each venue suggestion.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests cover actual MCP subprocess discovery/calls, mixed local/fallback routing,
model invocation order, unknown weather, malformed API responses, timezones,
forecast/history selection, and invalid itinerary rejection. API tests use an
HTTP mock transport; Hugging Face is mocked so tests require no credentials.

## Suggested article narrative

1. Start with the user's request: plan a city trip for specific dates.
2. Show the local weather function, then expose it as an MCP tool.
3. Show tool discovery and a real MCP call independently of an LLM.
4. Add LangGraph's per-date fallback branch and explain `not_found` versus errors.
5. Pass the city and weather to Qwen, and inspect the attractions it proposes.
6. Show validation and the three demonstrations: local hit, fallback, unavailable.
7. Explain why deterministic retrieval and model-based planning are separate.

Natural-language input parsing, live attraction search, route calculation, and
model-selected tool calls are possible follow-up articles rather than hidden
features of this example.

## References and attribution

- [LangChain MCP integration](https://docs.langchain.com/oss/python/langchain/mcp)
- [FastMCP tools](https://gofastmcp.com/docs/servers/tools)
- [LangGraph workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents)
- [LangChain Hugging Face integration](https://docs.langchain.com/oss/python/integrations/chat/huggingface)
- [Open-Meteo forecasts](https://open-meteo.com/en/docs)
- [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api)

Live weather data is attributed to Open-Meteo under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its hosted API's usage
terms are separate; check them for commercial deployment. Synthetic fixtures
are not Open-Meteo data. This project does not publish anything to Medium.
