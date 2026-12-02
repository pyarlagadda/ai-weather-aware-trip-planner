"""The second tool: an online weather API, or explicit offline fixtures."""
from datetime import date as Date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from langchain_core.tools import BaseTool, tool

from trip_planner.catalog import FIXTURE_SEARCH_NAMES, FIXTURE_TIMEZONES, load_json, normalize_city
from trip_planner.geocoding import CityLocation, lookup_city_online, search_city
from trip_planner.models import PERIOD_HOURS, WeatherPeriod, WeatherResult
from trip_planner.logging_utils import timed_step

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def describe_code(code: int | float) -> str:
    if code == 0:
        return "Clear"
    if code in (1, 2, 3):
        return "Partly cloudy or overcast"
    if code in (45, 48):
        return "Fog"
    if code in (71, 73, 75, 77, 85, 86):
        return "Snow"
    if code >= 95:
        return "Thunderstorms"
    return "Rain or drizzle"


def summarize_hourly(payload: dict[str, Any], day: Date) -> list[WeatherPeriod]:
    """Require all three hours of every period; never fill gaps with dry weather."""
    hourly = payload["hourly"]
    times = [datetime.fromisoformat(t) for t in hourly["time"]]
    periods = []
    for name, (start, end) in PERIOD_HOURS.items():
        indices = [i for i, time in enumerate(times)
                   if time.date() == day and start <= time.hour < end]
        if len(indices) != end - start or {times[i].hour for i in indices} != set(range(start, end)):
            raise ValueError(f"Incomplete {name} hourly weather.")

        def values(field: str) -> list[int | float]:
            result = [hourly[field][i] for i in indices]
            if any(v is None for v in result):
                raise ValueError(f"Missing {field} values.")
            return result

        temps = values("temperature_2m")
        codes = values("weather_code")
        probability = None
        if "precipitation_probability" in hourly:
            probability = max(values("precipitation_probability"))
        # Use the most extreme temperature to avoid hiding a cold/hot hour.
        temperature = min(temps) if min(temps) < 5 else max(temps)
        periods.append(WeatherPeriod(
            period=name, temperature_c=temperature,
            precipitation_probability_pct=probability,
            precipitation_mm=sum(values("precipitation")),
            wind_kph=max(values("wind_speed_10m")),
            conditions=", ".join(dict.fromkeys(describe_code(c) for c in codes)),
            severe=any(c in (56, 57, 66, 67, 75, 86, 95, 96, 99) for c in codes),
        ))
    return periods


async def fetch_online_weather(
    city: str, date: str, *, client: httpx.AsyncClient | None = None,
    today: Date | None = None,
    location: CityLocation | None = None,
) -> WeatherResult:
    day = Date.fromisoformat(date)
    name = normalize_city(city)
    if location is None:
        query = FIXTURE_SEARCH_NAMES.get(name, city)
        location = await search_city(query, client=client) if client is not None else await lookup_city_online.ainvoke({"city": query})
    today = today or datetime.now(ZoneInfo(location["timezone"])).date()
    delta = (day - today).days
    historical = delta <= -5
    url = ARCHIVE_URL if historical else FORECAST_URL
    kind = "historical" if historical else ("forecast" if delta >= 0 else "historical_forecast")
    base = dict(city=name, date=day, timezone=location["timezone"], source=url, data_kind=kind)
    if delta > 15 or day < Date(1940, 1, 1):
        return WeatherResult(**base, status="unavailable",
                             message="Date is outside the supported weather window (1940 through today + 15 days).")
    variables = "temperature_2m,precipitation,wind_speed_10m,weather_code"
    if not historical:
        variables += ",precipitation_probability"
    params = dict(latitude=location["latitude"], longitude=location["longitude"],
                  timezone=location["timezone"], start_date=day.isoformat(),
                  end_date=day.isoformat(), hourly=variables,
                  temperature_unit="celsius", wind_speed_unit="kmh", precipitation_unit="mm")
    try:
        with timed_step(f"Weather API HTTP request: {name}, {day} ({kind})") as info:
            if client is None:
                async with httpx.AsyncClient(timeout=20) as owned_client:
                    response = await owned_client.get(url, params=params)
            else:
                response = await client.get(url, params=params)
            response.raise_for_status()
            info["result"] = f"HTTP {response.status_code}; source={url}"
        with timed_step("Validate and summarize hourly weather into three periods"):
            periods = summarize_hourly(response.json(), day)
        return WeatherResult(**base, status="found", periods=periods,
                             message="Historical reanalysis; not a forecast." if historical
                             else "Weather times use the city's timezone. " + location.get("display_name", name))
    except httpx.HTTPError as exc:
        return WeatherResult(**base, status="error",
                             message=f"Weather provider request failed ({type(exc).__name__}).")
    except (KeyError, IndexError, TypeError, ValueError):
        return WeatherResult(**base, status="unavailable",
                             message="Provider did not return complete, valid hourly weather for this date.")


async def fetch_fixture_weather(city: str, date: str) -> WeatherResult:
    name = normalize_city(city)
    day = Date.fromisoformat(date)
    periods = load_json("fallback_weather.json").get(name, {}).get(day.isoformat())
    return WeatherResult(
        city=name, date=day, timezone=FIXTURE_TIMEZONES.get(name, "unknown"), source="fallback_fixture",
        data_kind="synthetic" if periods else "none", status="found" if periods else "unavailable",
        periods=periods or [], message="Offline stand-in for the online tool; no internet call was made."
        if periods else "No offline fallback fixture for this date; weather remains unknown.",
    )


def make_online_tool(offline: bool = False) -> BaseTool:
    locations: dict[str, CityLocation] = {}

    @tool
    async def get_online_weather(city: str, date: str) -> dict[str, Any]:
        """Fetch city weather for an ISO date after a local dataset miss.

        Live mode calls Open-Meteo. Explicit offline mode returns synthetic fixtures.
        """
        if offline:
            return (await fetch_fixture_weather(city, date)).model_dump(mode="json")
        if city not in locations:
            locations[city] = await lookup_city_online.ainvoke({"city": FIXTURE_SEARCH_NAMES.get(city, city)})
        return (await fetch_online_weather(city, date, location=locations[city])).model_dump(mode="json")

    return get_online_weather
