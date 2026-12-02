from collections.abc import Awaitable, Callable
from datetime import date, timedelta
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TripRequest(StrictModel):
    city: str
    start_date: date
    end_date: date

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if not 0 <= (self.end_date - self.start_date).days <= 6:
            raise ValueError("Choose an inclusive trip length of 1 to 7 days.")
        return self

    @property
    def dates(self) -> list[date]:
        return [self.start_date + timedelta(days=i)
                for i in range((self.end_date - self.start_date).days + 1)]


PeriodName = Literal["morning", "afternoon", "evening"]
PERIOD_HOURS: dict[PeriodName, tuple[int, int]] = {"morning": (9, 12), "afternoon": (13, 16), "evening": (17, 20)}


class WeatherPeriod(StrictModel):
    period: PeriodName
    temperature_c: float
    precipitation_probability_pct: float | None = Field(default=None, ge=0, le=100)
    precipitation_mm: float = Field(ge=0)
    wind_kph: float = Field(ge=0)
    conditions: str
    severe: bool = False


class WeatherResult(StrictModel):
    city: str
    date: date
    status: Literal["found", "not_found", "unavailable", "error"]
    source: str
    data_kind: Literal["synthetic", "forecast", "historical", "historical_forecast", "none"]
    timezone: str
    periods: list[WeatherPeriod] = Field(default_factory=list)
    message: str = ""

    @model_validator(mode="after")
    def consistent_result(self) -> Self:
        if self.status == "found":
            names = [p.period for p in self.periods]
            if sorted(names) != sorted(PERIOD_HOURS):
                raise ValueError("A found day must contain exactly three weather periods.")
            if self.data_kind == "none":
                raise ValueError("A found day must identify its data kind.")
        elif self.periods:
            raise ValueError("A missing or failed result cannot contain weather periods.")
        return self


class SuggestedPlace(StrictModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=180)
    setting: Literal["indoor", "outdoor"]


class Visit(StrictModel):
    period: PeriodName
    start: str = Field(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    end: str = Field(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    place: SuggestedPlace
    reason: str = Field(min_length=1, max_length=1000)


class DayPlan(StrictModel):
    date: date
    visits: list[Visit] = Field(min_length=3, max_length=3)


class Itinerary(StrictModel):
    days: list[DayPlan]


Planner = Callable[[TripRequest, list[WeatherResult]], Awaitable[Itinerary]]


def outdoor_ok(weather: WeatherPeriod | None) -> bool:
    """Simple, documented demo preference rules; not a severe-weather advisory."""
    return weather is not None and (
        not weather.severe
        and 5 <= weather.temperature_c <= 32
        and weather.wind_kph < 35
        and weather.precipitation_mm < 0.5
        and (weather.precipitation_probability_pct or 0) < 50
    )
