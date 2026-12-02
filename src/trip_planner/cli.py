import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from trip_planner.catalog import normalize_city
from trip_planner.models import TripRequest
from trip_planner.planning import make_huggingface_planner, template_planner
from trip_planner.rendering import render_markdown, render_weather
from trip_planner.weather import make_online_tool
from trip_planner.workflow import TripState, build_graph
from trip_planner.logging_utils import configure_logging, logger, timed_step


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Weather-aware trip planner: MCP -> LangGraph -> Hugging Face")
    result.add_argument("--city", default="Chicago", help="City name; qualify online searches with state/country")
    result.add_argument("--weather-only", action="store_true", help="Get weather without running a planner")
    result.add_argument("--start", help="First date, YYYY-MM-DD (inclusive)")
    result.add_argument("--end", help="Last date, YYYY-MM-DD (inclusive; defaults to --start)")
    result.add_argument("--demo", action="store_true", help="Offline fixtures + template planner; defaults to Dec 5-7, 2026")
    result.add_argument("--weather", choices=["online", "fixtures"], default="online", help="Fallback source")
    result.add_argument("--planner", choices=["huggingface", "local", "template"], default="local")
    result.add_argument("--output", type=Path, help="Save Markdown (.md) and structured results (.json) using this stem")
    result.add_argument("--log-file", type=Path, help="Also append progress and step timings to this file")
    return result


async def run(args: argparse.Namespace) -> TripState:
    from trip_planner.mcp_client import local_weather_tool

    city = normalize_city(args.city)
    if not city:
        raise ValueError("Provide a city name.")
    start = args.start or ("2026-12-05" if args.demo else None)
    end = args.end or ("2026-12-07" if args.demo and not args.start else start)
    if not start:
        raise ValueError("Provide --start YYYY-MM-DD, or use --demo.")
    request = TripRequest(city=city, start_date=start, end_date=end)
    offline = args.demo or args.weather == "fixtures"
    if offline:
        print("Weather fallback: offline fixtures only. Use --weather online (without --demo) for live lookup.", file=sys.stderr)
    use_template = args.demo or args.planner == "template"
    if args.weather_only:
        planner, planner_name = None, "none (weather only)"
    elif use_template:
        planner, planner_name = template_planner, "offline template (no LLM)"
    elif args.planner == "local":
        from trip_planner.local_model import make_local_planner
        planner, planner_name = make_local_planner(), "local Qwen3-4B Q4_K_M (CPU)"
    else:
        planner, planner_name = make_huggingface_planner(), "Hugging Face hosted LLM"
    logger.info("REQUEST | %s | %s through %s", city, start, end)
    logger.info("WEATHER POLICY | Always MCP local first; on not_found -> %s", "OFFLINE fixtures (no internet)" if offline else "ONLINE Open-Meteo (no token)")
    logger.info("PLANNER | %s", planner_name)
    startup = time.perf_counter()
    logger.info("START | Connect to local MCP subprocess")
    async with local_weather_tool() as local_tool:
        logger.info("DONE | MCP connection ready (including discovery) | %.3fs", time.perf_counter() - startup)
        graph = build_graph(local_tool, make_online_tool(offline=offline), planner)
        # Seven days can exceed LangGraph's default recursion limit.
        with timed_step("LangGraph workflow (weather retrieval + planning)"):
            state = await graph.ainvoke({"request": request}, config={"recursion_limit": 50})
    with timed_step("Render output"):
        markdown = render_weather(request, state["weather"], state["trace"]) if args.weather_only else render_markdown(request, state["weather"], state["itinerary"], state["trace"], planner_name)
    print(markdown)
    if args.output:
        save_started = time.perf_counter()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.with_suffix(".md").write_text(markdown, encoding="utf-8")
        payload = dict(request=request.model_dump(mode="json"), planner=planner_name,
                       attraction_source=None if args.weather_only else ("generic_placeholders" if use_template else "model_knowledge_unverified"),
                       fallback="fixtures" if offline else "Open-Meteo",
                       weather=[w.model_dump(mode="json") for w in state["weather"]],
                       itinerary=state["itinerary"].model_dump(mode="json") if "itinerary" in state else None, trace=state["trace"])
        args.output.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("SAVED | %s and %s | %.3fs", args.output.with_suffix(".md"), args.output.with_suffix(".json"), time.perf_counter() - save_started)
    return state


def main() -> None:
    load_dotenv()
    args = parser().parse_args()
    configure_logging(args.log_file)
    try:
        with timed_step("TOTAL run (including startup and output)"):
            asyncio.run(run(args))
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
