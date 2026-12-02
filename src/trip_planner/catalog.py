import json
from importlib.resources import files
from typing import Any

# Location metadata only for the bundled synthetic weather fixtures.
FIXTURE_TIMEZONES = {
    "Chicago": "America/Chicago", "New York": "America/New_York",
    "Seattle": "America/Los_Angeles",
}
FIXTURE_ALIASES = {
    "chicago, il": "Chicago", "chicago, illinois": "Chicago",
    "nyc": "New York", "new york city": "New York",
    "seattle, wa": "Seattle", "seattle, washington": "Seattle",
}
FIXTURE_SEARCH_NAMES = {
    "Chicago": "Chicago, Illinois",
    "New York": "New York, US",
    "Seattle": "Seattle, Washington",
}


WeatherPeriodsByDate = dict[str, list[dict[str, Any]]]


def load_json(name: str) -> dict[str, WeatherPeriodsByDate]:
    """Read weather periods grouped first by city and then by ISO date."""
    return json.loads(files("trip_planner").joinpath("data", name).read_text(encoding="utf-8"))


def normalize_city(city: str) -> str:
    clean = " ".join(city.split())
    key = clean.casefold()
    return FIXTURE_ALIASES.get(key, next(
        (name for name in FIXTURE_TIMEZONES if name.casefold() == key), clean,
    ))
