from unittest.mock import AsyncMock

import pytest

from trip_planner.models import TripRequest
from trip_planner.planning import template_planner
from trip_planner.server import lookup_local_weather
from trip_planner.weather import fetch_fixture_weather
from trip_planner.workflow import build_graph


def request(start="2026-12-05", end="2026-12-07"):
    return TripRequest(city="Chicago", start_date=start, end_date=end)


def tools_and_planner():
    events = []

    async def local(arguments):
        events.append(("local", arguments["date"]))
        return lookup_local_weather(**arguments).model_dump(mode="json")

    async def online(arguments):
        events.append(("online", arguments["date"]))
        return (await fetch_fixture_weather(**arguments)).model_dump(mode="json")

    async def planner(trip, weather):
        events.append(("plan", len(weather)))
        return await template_planner(trip, weather)

    return AsyncMock(ainvoke=AsyncMock(side_effect=local)), AsyncMock(ainvoke=AsyncMock(side_effect=online)), planner, events


async def test_only_missing_dates_use_fallback_before_planning():
    local, online, planner, events = tools_and_planner()
    state = await build_graph(local, online, planner).ainvoke({"request": request()})
    assert events == [("local", "2026-12-05"), ("local", "2026-12-06"),
                      ("online", "2026-12-06"), ("local", "2026-12-07"), ("plan", 3)]
    assert [w.source for w in state["weather"]] == ["local_fixture", "fallback_fixture", "local_fixture"]


async def test_local_hit_never_calls_online():
    local, online, planner, events = tools_and_planner()
    await build_graph(local, online, planner).ainvoke({"request": request(end="2026-12-05")})
    online.ainvoke.assert_not_called()


async def test_unknown_weather_remains_unknown_and_plan_is_provisional():
    local, online, planner, events = tools_and_planner()
    state = await build_graph(local, online, planner).ainvoke({"request": request("2026-12-08", "2026-12-08")})
    assert state["weather"][0].status == "unavailable"
    assert state["weather"][0].periods == []
    assert all("provisional" in v.reason for v in state["itinerary"].days[0].visits)


async def test_invented_missing_weather_reasons_are_removed():
    local, online, _, events = tools_and_planner()

    async def hallucinating_planner(trip, weather):
        plan = await template_planner(trip, weather)
        for day in plan.days:
            for visit in day.visits:
                visit.reason = "Synthetic weather illustrates a cold morning; travel is safe."
        return plan

    state = await build_graph(local, online, hallucinating_planner).ainvoke(
        {"request": request("2026-12-08", "2026-12-08")})
    for visit in state["itinerary"].days[0].visits:
        assert "Weather is unavailable" in visit.reason
        assert "provisional indoor" in visit.reason
        assert "cold morning" not in visit.reason
        assert "travel is safe" not in visit.reason


async def test_mcp_failure_is_not_disguised_as_dataset_miss():
    local, online, planner, events = tools_and_planner()
    local.ainvoke.side_effect = RuntimeError("MCP disconnected")
    with pytest.raises(RuntimeError, match="disconnected"):
        await build_graph(local, online, planner).ainvoke({"request": request()})
    online.ainvoke.assert_not_called()
    assert events == []


async def test_reject_wrong_date_from_tool():
    local, online, planner, events = tools_and_planner()
    local.ainvoke.side_effect = None
    local.ainvoke.return_value = lookup_local_weather("Chicago", "2026-12-07").model_dump(mode="json")
    with pytest.raises(ValueError, match="wrong city or date"):
        await build_graph(local, online, planner).ainvoke({"request": request()})


async def test_seven_day_trip_completes():
    local, online, planner, events = tools_and_planner()
    state = await build_graph(local, online, planner).ainvoke(
        {"request": request("2026-12-05", "2026-12-11")}, config={"recursion_limit": 50})
    assert len(state["itinerary"].days) == 7


@pytest.mark.parametrize("start,end", [("2026-12-07", "2026-12-05"), ("2026-12-01", "2026-12-08")])
def test_invalid_ranges(start, end):
    with pytest.raises(ValueError, match="1 to 7"):
        request(start, end)
