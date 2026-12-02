import sys
from types import SimpleNamespace

import pytest

from trip_planner.local_model import make_local_planner
from trip_planner.models import TripRequest
from trip_planner.server import lookup_local_weather


def test_missing_weights_fail_without_downloading(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL_MODEL_PATH", str(tmp_path / "missing.gguf"))
    with pytest.raises(ValueError, match="download_model"):
        make_local_planner()


async def test_local_model_loads_lazily_validates_and_closes(monkeypatch, tmp_path):
    path = tmp_path / "model.gguf"
    path.touch()
    monkeypatch.setenv("LOCAL_MODEL_PATH", str(path))
    request = TripRequest(city="Chicago", start_date="2026-12-05", end_date="2026-12-05")
    weather = [lookup_local_weather("Chicago", "2026-12-05")]
    names = ["Named Chicago park", "Named Chicago museum", "Named Chicago plaza"]
    events = []

    class Model:
        def __init__(self, **kwargs):
            events.append("load")

        def create_completion(self, **kwargs):
            assert "local_fixture" in kwargs["prompt"]
            assert '"candidates"' not in kwargs["prompt"]
            index = events.count("generate")
            assert names[index] not in kwargs["prompt"]
            events.append("generate")
            import json
            return {"choices": [{"text": json.dumps({"name": names[index], "setting": "indoor" if index == 1 else "outdoor"})}]}

        def close(self):
            events.append("close")

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(
        Llama=Model, LlamaGrammar=SimpleNamespace(from_json_schema=lambda *a, **kw: object())))
    planner = make_local_planner()
    assert events == []
    result = await planner(request, weather)
    assert [visit.place.name for visit in result.days[0].visits] == names
    assert events == ["load", "generate", "generate", "generate", "close"]
