from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from trip_planner.models import TripRequest
from trip_planner.planning import (
    make_huggingface_planner, parse_itinerary, template_planner, validate_itinerary,
)
from trip_planner.server import lookup_local_weather


def inputs():
    return (TripRequest(city="Chicago", start_date="2026-12-05", end_date="2026-12-05"),
            [lookup_local_weather("Chicago", "2026-12-05")])


async def test_template_uses_outdoors_during_dry_period_and_indoors_during_rain():
    request, weather = inputs()
    result = await template_planner(request, weather)
    assert result.days[0].visits[0].place.setting == "outdoor"
    assert result.days[0].visits[1].place.setting == "indoor"
    validate_itinerary(result, request, weather)


@pytest.mark.parametrize("mutation", ["date", "duration", "time", "rain", "duplicate"])
async def test_rejects_invalid_model_plans(mutation):
    request, weather = inputs()
    result = await template_planner(request, weather)
    visit = result.days[0].visits[1]
    if mutation == "date":
        result.days = []
    elif mutation == "duration":
        visit.end = "13:01"
    elif mutation == "time":
        visit.start = "08:00"
    elif mutation == "rain":
        # A valid-duration outdoor visit in the wet afternoon must still fail.
        visit.place.setting = "outdoor"
        visit.end = "14:30"
    else:
        visit.place.name = result.days[0].visits[0].place.name.upper()
    with pytest.raises(ValueError):
        validate_itinerary(result, request, weather)


async def test_huggingface_is_lazy_and_receives_weather(monkeypatch):
    import langchain_huggingface

    request, weather = inputs()
    expected = await template_planner(request, weather)
    calls = []
    response = SimpleNamespace(content=expected.model_dump_json())
    model = SimpleNamespace(ainvoke=AsyncMock(return_value=response))

    def endpoint(**kwargs):
        calls.append("created")
        return object()

    monkeypatch.setenv("HUGGINGFACEHUB_API_TOKEN", "test-token")
    monkeypatch.setenv("HF_MODEL_ID", "test/model")
    monkeypatch.setattr(langchain_huggingface, "HuggingFaceEndpoint", endpoint)
    monkeypatch.setattr(langchain_huggingface, "ChatHuggingFace", lambda **kwargs: model)
    planner = make_huggingface_planner()
    assert calls == []
    actual = await planner(request, weather)
    assert actual == expected
    assert calls == ["created"]
    assert "local_fixture" in model.ainvoke.call_args.args[0][1].content


def test_missing_hf_configuration_is_actionable(monkeypatch):
    monkeypatch.delenv("HUGGINGFACEHUB_API_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_MODEL_ID", raising=False)
    with pytest.raises(ValueError, match="HF_MODEL_ID"):
        make_huggingface_planner()


async def test_json_code_fences_are_supported():
    result = await template_planner(*inputs())
    assert parse_itinerary("```json\n" + result.model_dump_json() + "\n```") == result
