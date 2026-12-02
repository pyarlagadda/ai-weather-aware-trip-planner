"""Public Open-Meteo city search: no API key or model inference."""
from typing_extensions import TypedDict
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from langchain_core.tools import tool
from trip_planner.logging_utils import timed_step

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"


class CityLocation(TypedDict):
    latitude: float
    longitude: float
    timezone: str
    display_name: str
    source: str


async def search_city(city: str, *, client: httpx.AsyncClient | None = None) -> CityLocation:
    params = {"name": city.strip(), "count": 10, "language": "en", "format": "json"}
    if len(params["name"]) < 2:
        raise ValueError("Enter a city name with at least two characters.")
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=20) as owned:
                response = await owned.get(GEOCODING_URL, params=params)
        else:
            response = await client.get(GEOCODING_URL, params=params)
        response.raise_for_status()
        results = response.json().get("results", [])
        if not results:
            raise ValueError(f"City {city!r} was not found. Try 'City, State' or 'City, Country'.")
        # Keep exact name matches when the service also returns prefix matches.
        exact = [r for r in results if r["name"].casefold() == city.split(",")[0].strip().casefold()]
        results = exact or results
        if len(results) > 1:
            options = "; ".join(dict.fromkeys(
                f"{r['name']}, {r.get('admin1', '')}, {r.get('country', '')}" for r in results))
            raise ValueError(f"Ambiguous city {city!r}. Add a state or country. Matches: {options}")
        item = results[0]
        ZoneInfo(item["timezone"])
        latitude, longitude = float(item["latitude"]), float(item["longitude"])
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError("City lookup returned invalid coordinates.")
        return {"latitude": latitude, "longitude": longitude, "timezone": item["timezone"],
                "display_name": ", ".join(filter(None, [item["name"], item.get("admin1"), item.get("country")])),
                "source": GEOCODING_URL}
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Online city lookup failed ({type(exc).__name__}). Try again later.") from None
    except (KeyError, TypeError, ZoneInfoNotFoundError):
        raise ValueError("City lookup returned incomplete location information.") from None


@tool
async def lookup_city_online(city: str) -> CityLocation:
    """Find coordinates and timezone for a city, optionally qualified by state/country.

    Uses Open-Meteo without an API key. Ambiguous results require a more specific name.
    """
    with timed_step(f"Online city lookup: {city}") as info:
        result = await search_city(city)
        info["result"] = result["display_name"]
        return result
