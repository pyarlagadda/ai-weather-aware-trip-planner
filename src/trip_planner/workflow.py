"""Explicit routing. No language-model call occurs inside weather retrieval."""
import json
from typing import Literal, TypedDict

from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from langgraph.graph import END, START, StateGraph

from trip_planner.models import Itinerary, Planner, TripRequest, WeatherResult
from trip_planner.logging_utils import logger, timed_step

class TripState(TypedDict, total=False):
    request: TripRequest
    index: int
    weather: list[WeatherResult]
    current: WeatherResult
    trace: list[str]
    itinerary: Itinerary


def decode_tool_result(result: object) -> WeatherResult:
    # MCP adapters may return structured data or text content blocks.
    if isinstance(result, WeatherResult):
        return result
    if isinstance(result, dict):
        return WeatherResult.model_validate(result)
    if hasattr(result, "content"):
        result = result.content
    if isinstance(result, list):
        result = "".join(block["text"] for block in result
                         if isinstance(block, dict) and block.get("type") == "text")
    if isinstance(result, str):
        return WeatherResult.model_validate(json.loads(result))
    raise ValueError("Unexpected weather tool response.")


def build_graph(local_tool: BaseTool, online_tool: BaseTool, planner: Planner | None) -> CompiledStateGraph:
    def initialize(state: TripState) -> TripState:
        return {"index": 0, "weather": [], "trace": []}

    async def call_weather(state: TripState, selected_tool: BaseTool, label: str) -> TripState:
        request = state["request"]
        day = request.dates[state["index"]]
        with timed_step(f"{label} weather lookup: {request.city}, {day}") as timing:
            result = decode_tool_result(await selected_tool.ainvoke({
                "city": request.city, "date": day.isoformat(),
            }))
            if result.city != request.city or result.date != day:
                raise ValueError("Weather tool returned the wrong city or date.")
            timing["result"] = f"status={result.status}; source={result.source}; data={result.data_kind}"
        return {"current": result, "trace": [*state["trace"],
                f"{label} {day}: {result.status} ({result.source}) [{timing['elapsed_seconds']:.3f}s]"]}

    async def local_weather(state: TripState) -> TripState:
        return await call_weather(state, local_tool, "MCP local")

    async def online_weather(state: TripState) -> TripState:
        return await call_weather(state, online_tool, "Fallback")

    def route_local(state: TripState) -> Literal["online_weather", "collect"]:
        # Operational errors are not silently disguised as normal dataset misses.
        status = state["current"].status
        if status == "not_found":
            logger.info("ROUTE | %s: local MISS -> configured fallback tool", state["current"].date)
            return "online_weather"
        logger.info("ROUTE | %s: local status=%s -> fallback SKIPPED", state["current"].date, status)
        return "collect"

    def collect(state: TripState) -> TripState:
        return {"weather": [*state["weather"], state["current"]], "index": state["index"] + 1}

    def next_date(state: TripState) -> Literal["local_weather", "plan"]:
        return "local_weather" if state["index"] < len(state["request"].dates) else "plan"

    async def plan(state: TripState) -> TripState:
        if planner is None:
            logger.info("SKIP | Weather-only request; no planner invocation")
            return {"trace": [*state["trace"], "Weather-only request; no model invoked."]}
        from trip_planner.planning import ground_missing_weather, validate_itinerary

        logger.info("READY | All %d weather dates collected; planning may now begin", len(state["weather"]))
        with timed_step("Planner execution") as planning_time:
            itinerary = await planner(state["request"], state["weather"])
        with timed_step("Validate schedule and ground missing-weather explanations"):
            validate_itinerary(itinerary, state["request"], state["weather"])
            itinerary = ground_missing_weather(itinerary, state["weather"])
        return {"itinerary": itinerary, "trace": [*state["trace"],
                f"Planning invoked after all weather results were collected. [{planning_time['elapsed_seconds']:.3f}s]"]}

    graph = StateGraph(TripState)
    graph.add_node("initialize", initialize)
    graph.add_node("local_weather", local_weather)
    graph.add_node("online_weather", online_weather)
    graph.add_node("collect", collect)
    graph.add_node("plan", plan)
    graph.add_edge(START, "initialize")
    graph.add_edge("initialize", "local_weather")
    graph.add_conditional_edges("local_weather", route_local, ["online_weather", "collect"])
    graph.add_edge("online_weather", "collect")
    graph.add_conditional_edges("collect", next_date, ["local_weather", "plan"])
    graph.add_edge("plan", END)
    return graph.compile()
