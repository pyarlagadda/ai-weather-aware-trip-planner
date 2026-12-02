import logging

import pytest

from trip_planner.logging_utils import timed_step
from trip_planner.planning import template_planner
from trip_planner.models import TripRequest
from trip_planner.server import lookup_local_weather
from trip_planner.weather import make_online_tool
from trip_planner.workflow import build_graph
from unittest.mock import AsyncMock


def test_timing_records_success_and_failure_without_exception_details(caplog):
    caplog.set_level(logging.INFO, logger="trip_planner")
    with timed_step("test step") as info:
        info["result"] = "found"
    assert info["elapsed_seconds"] >= 0
    assert "START | test step" in caplog.text
    assert "DONE | test step" in caplog.text
    with pytest.raises(ValueError):
        with timed_step("bad step"):
            raise ValueError("secret must not appear")
    assert "FAILED | bad step" in caplog.text
    assert "secret must not appear" not in caplog.text


async def test_logs_local_routing_attraction_source_and_timings(caplog):
    caplog.set_level(logging.INFO, logger="trip_planner")
    local = AsyncMock()
    local.ainvoke.side_effect = lambda args: lookup_local_weather(**args).model_dump(mode="json")
    graph = build_graph(local, make_online_tool(offline=True), template_planner)
    state = await graph.ainvoke({"request": TripRequest(city="Chicago", start_date="2026-12-05", end_date="2026-12-06")})
    assert "fallback SKIPPED" in caplog.text
    assert "local MISS -> configured fallback tool" in caplog.text
    assert "weather dates collected; planning may now begin" in caplog.text
    assert "DONE | Planner execution" in caplog.text
    assert all("s]" in line for line in state["trace"])
