from datetime import date

import httpx
import pytest

from trip_planner.geocoding import GEOCODING_URL, search_city
from trip_planner.server import lookup_local_weather
from trip_planner.weather import fetch_online_weather, fetch_fixture_weather
from trip_planner.cli import parser, run


def location(name="Austin"):
    return dict(name=name, admin1="Texas", country="United States", latitude=30.27,
                longitude=-97.74, timezone="America/Chicago")


async def test_online_city_and_weather_without_token():
    requests = []

    def handler(request):
        requests.append(request)
        assert "apikey" not in request.url.params
        assert "authorization" not in request.headers
        if str(request.url).startswith(GEOCODING_URL):
            return httpx.Response(200, json={"results": [location()]})
        assert request.url.params["latitude"] == "30.27"
        assert request.url.params["timezone"] == "America/Chicago"
        return httpx.Response(200, json={"hourly": {
            "time": [f"2026-12-05T{hour:02d}:00" for hour in range(24)],
            "temperature_2m": [20] * 24, "precipitation": [0] * 24,
            "precipitation_probability": [0] * 24, "wind_speed_10m": [10] * 24,
            "weather_code": [0] * 24}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await fetch_online_weather("Austin, Texas", "2026-12-05", client=client, today=date(2026, 12, 1))
    assert result.status == "found"
    assert result.city == "Austin, Texas"
    assert len(requests) == 2


@pytest.mark.parametrize("results,message", [([], "not found"), ([location(), location()], "Ambiguous")])
async def test_missing_or_ambiguous_city(results, message):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"results": results}))) as client:
        with pytest.raises(ValueError, match=message):
            await search_city("Austin", client=client)


async def test_geocoding_network_failure():
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503))) as client:
        with pytest.raises(RuntimeError, match="lookup failed"):
            await search_city("Austin", client=client)


async def test_unknown_city_is_local_miss_and_offline_stays_offline():
    assert lookup_local_weather("Austin, Texas", "2026-12-05").status == "not_found"
    assert (await fetch_fixture_weather("Austin, Texas", "2026-12-05")).status == "unavailable"


async def test_weather_only_does_not_require_model_or_attractions(monkeypatch, capfd):
    monkeypatch.delenv("HF_MODEL_ID", raising=False)
    args = parser().parse_args(["--city", "Austin, Texas", "--start", "2026-12-05", "--weather-only", "--weather", "fixtures"])
    state = await run(args)
    assert "itinerary" not in state
    assert state["weather"][0].status == "unavailable"
    assert "no model invoked" in capfd.readouterr().out
