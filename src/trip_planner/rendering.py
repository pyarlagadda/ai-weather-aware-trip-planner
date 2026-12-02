from trip_planner.models import Itinerary, TripRequest, WeatherResult


def render_weather(request: TripRequest, weather: list[WeatherResult], trace: list[str]) -> str:
    lines = [f"# Weather for {request.city}", ""]
    for result in weather:
        lines.extend([f"## {result.date}", "",
                      f"Status: {result.status} | Type: {result.data_kind} | Timezone: {result.timezone}",
                      f"Source: {result.source}", result.message, ""])
        for p in result.periods:
            chance = "unknown" if p.precipitation_probability_pct is None else f"{p.precipitation_probability_pct:g}%"
            lines.append(f"- {p.period}: {p.temperature_c:g} C, rain chance {chance}, "
                         f"precipitation {p.precipitation_mm:g} mm, wind {p.wind_kph:g} km/h; {p.conditions}")
        lines.append("")
    lines.extend(["```text", *trace, "```", "", "Weather: [Open-Meteo](https://open-meteo.com/) "
                  "([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); "
                  "city lookup: Open-Meteo / GeoNames. Synthetic fixtures are labeled separately."])
    return "\n".join(lines)


def render_markdown(request: TripRequest, weather: list[WeatherResult], itinerary: Itinerary,
                    trace: list[str], planner_name: str) -> str:
    by_date = {w.date: w for w in weather}
    lines = [f"# {request.city}: weather-aware trip plan", "",
             f"{request.start_date} through {request.end_date} | Planner: **{planner_name}**", "",
             ("Attraction source: generic activity placeholders." if "template" in planner_name else
              "Attraction source: model knowledge. Place names and indoor/outdoor labels are unverified."), "",
             "Times are city-local. Verify venues, opening hours, tickets, and travel before using this itinerary.", "",
             "Gaps between visits are reserved for meals and travel; travel times are not calculated.", ""]
    if any(w.data_kind == "synthetic" for w in weather):
        lines.extend(["> DEMO DATA: This plan contains synthetic weather. It is not a real weather forecast.", ""])
    for day in itinerary.days:
        result = by_date[day.date]
        lines.extend([f"## {day.date}", "",
                      f"Weather: **{result.status}** | Source: `{result.source}` | Type: `{result.data_kind}`", "",
                      result.message, ""])
        if result.status != "found":
            lines.extend(["> PROVISIONAL: Weather is unknown. Indoor choices do not establish safe travel conditions.", ""])
        if any(p.severe for p in result.periods):
            lines.extend(["> Severe conditions are present in the supplied data. Reconsider travel and check local advisories.", ""])
        for p in result.periods:
            chance = "not supplied" if p.precipitation_probability_pct is None else f"{p.precipitation_probability_pct:g}%"
            lines.append(f"- **{p.period.title()}**: {p.temperature_c:g} C; rain chance {chance}; "
                         f"precipitation {p.precipitation_mm:g} mm; wind {p.wind_kph:g} km/h. {p.conditions}.")
        lines.extend(["", "| Time | Attraction | Setting | Why |", "| --- | --- | --- | --- |"])
        for v in day.visits:
            name = v.place.name.replace("|", "\\|").replace("\n", " ")
            reason = v.reason.replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {v.start}-{v.end} | {name} | {v.place.setting} | {reason} |")
        lines.append("")
    lines.extend(["## Execution trace", "", "```text", *trace, "```", "",
                  "Live weather attribution: [Open-Meteo](https://open-meteo.com/) "
                  "([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). "
                  "Fixture weather is synthetic and is not supplied by Open-Meteo.", ""])
    return "\n".join(lines)
