from datetime import date

import httpx
import pytest

from trip_planner.catalog import normalize_city
from trip_planner.server import lookup_local_weather
from trip_planner.weather import ARCHIVE_URL, FORECAST_URL, fetch_online_weather as get_online_weather, summarize_hourly


async def fetch_online_weather(*args, **kwargs):
    return await get_online_weather(*args, **kwargs, location={
        "latitude": 41.8781, "longitude": -87.6298, "timezone": "America/Chicago",
    })


def hourly(day="2026-12-06", probability=True):
    data = {"time": [f"{day}T{h:02d}:00" for h in range(24)],
            "temperature_2m": [10] * 24, "precipitation": [0.2] * 24,
            "wind_speed_10m": [12] * 24, "weather_code": [3] * 24}
    if probability:
        data["precipitation_probability"] = [30] * 24
    return {"hourly": data}


def test_city_normalization_and_invalid_city():
    assert normalize_city("  NYC ") == "New York"
    assert normalize_city(" CHICAGO ") == "Chicago"
    assert normalize_city("Springfield") == "Springfield"


def test_local_data_provenance_and_miss():
    assert lookup_local_weather("chicago", "2026-12-05").data_kind == "synthetic"
    assert lookup_local_weather("Chicago", "2026-12-06").status == "not_found"


async def test_forecast_coordinates_timezone_and_period_aggregation():
    def handler(request):
        assert str(request.url).startswith(FORECAST_URL)
        assert request.url.params["timezone"] == "America/Chicago"
        assert request.url.params["latitude"] == "41.8781"
        assert "precipitation_probability" in request.url.params["hourly"]
        return httpx.Response(200, json=hourly())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await fetch_online_weather("Chicago", "2026-12-06", client=client, today=date(2026, 12, 1))
    assert result.status == "found"
    assert result.data_kind == "forecast"
    assert result.periods[0].precipitation_mm == pytest.approx(0.6)
    assert result.periods[0].precipitation_probability_pct == 30


async def test_history_does_not_invent_rain_probability():
    def handler(request):
        assert str(request.url).startswith(ARCHIVE_URL)
        assert "precipitation_probability" not in request.url.params["hourly"]
        return httpx.Response(200, json=hourly("2026-11-01", probability=False))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await fetch_online_weather("Chicago", "2026-11-01", client=client, today=date(2026, 12, 1))
    assert result.data_kind == "historical"
    assert result.periods[0].precipitation_probability_pct is None


async def test_recent_past_uses_forecast_endpoint():
    def handler(request):
        assert str(request.url).startswith(FORECAST_URL)
        return httpx.Response(200, json=hourly("2026-11-30"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await fetch_online_weather("Chicago", "2026-11-30", client=client, today=date(2026, 12, 1))
    assert result.status == "found"
    assert result.data_kind == "historical_forecast"


@pytest.mark.parametrize("day", ["2027-01-01", "1939-12-31"])
async def test_out_of_range_makes_no_network_request(day):
    def handler(request):
        pytest.fail("Out-of-range dates should not call the API")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await fetch_online_weather("Chicago", day, client=client, today=date(2026, 12, 1))
    assert result.status == "unavailable"


@pytest.mark.parametrize("failure", ["http", "timeout", "null", "malformed", "missing_hour"])
async def test_provider_failure_never_fabricates_weather(failure):
    def handler(request):
        if failure == "http":
            return httpx.Response(503)
        if failure == "timeout":
            raise httpx.ReadTimeout("test timeout", request=request)
        data = hourly()
        if failure == "null":
            data["hourly"]["temperature_2m"][9] = None
        if failure == "malformed":
            data = {"bad": True}
        if failure == "missing_hour":
            data["hourly"]["time"][9] = "2026-12-06T08:00"
        return httpx.Response(200, json=data)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await fetch_online_weather("Chicago", "2026-12-06", client=client, today=date(2026, 12, 1))
    assert result.status == ("error" if failure in ("http", "timeout") else "unavailable")
    assert result.periods == []


def test_severe_and_extreme_hour_are_preserved():
    payload = hourly()
    payload["hourly"]["weather_code"][10] = 95
    payload["hourly"]["temperature_2m"][10] = -3
    result = summarize_hourly(payload, date(2026, 12, 6))
    assert result[0].severe is True
    assert result[0].temperature_c == -3
