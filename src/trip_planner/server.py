"""A separate MCP server: no network lookups and no language-model calls."""
from datetime import date as Date

from typing import Any

from fastmcp import FastMCP

from trip_planner.catalog import FIXTURE_TIMEZONES, load_json, normalize_city
from trip_planner.models import WeatherResult

mcp = FastMCP("Local city weather")


def lookup_local_weather(city: str, date: str) -> WeatherResult:
    day = Date.fromisoformat(date)
    name = normalize_city(city)
    periods = load_json("local_weather.json").get(name, {}).get(day.isoformat())
    return WeatherResult(
        city=name, date=day, timezone=FIXTURE_TIMEZONES.get(name, "unknown"),
        status="found" if periods else "not_found",
        source="local_fixture", data_kind="synthetic" if periods else "none",
        periods=periods or [],
        message="Synthetic article fixture; not actual weather." if periods
        else "No local weather record for this city and date.",
    )


@mcp.tool(annotations={"readOnlyHint": True, "destructiveHint": False})
def get_local_weather(city: str, date: str) -> dict[str, Any]:
    """Look up synthetic local weather by city and ISO date (YYYY-MM-DD).

    Cities without local records return a normal dataset miss with
    status=not_found. It is not an execution error. All times are city-local.
    """
    return lookup_local_weather(city, date).model_dump(mode="json")


def main() -> None:
    # stdout belongs to MCP; diagnostics must go to stderr.
    mcp.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
