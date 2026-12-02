import pytest

from trip_planner.mcp_client import local_weather_tool
from trip_planner.workflow import decode_tool_result


@pytest.mark.asyncio
async def test_real_mcp_subprocess_discovery_hit_and_miss():
    async with local_weather_tool() as tool:
        schema = tool.args
        assert "city" in schema and "date" in schema
        hit = decode_tool_result(await tool.ainvoke({"city": "Chicago", "date": "2026-12-05"}))
        miss = decode_tool_result(await tool.ainvoke({"city": "Chicago", "date": "2026-12-06"}))
    assert hit.status == "found"
    assert hit.data_kind == "synthetic"
    assert len(hit.periods) == 3
    assert miss.status == "not_found"
