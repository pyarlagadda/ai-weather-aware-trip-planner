"""Discover the tool and invoke it over a real subprocess MCP connection."""
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from langchain_core.tools import BaseTool
from langchain.mcp import MCPAdapter
from trip_planner.logging_utils import timed_step


@asynccontextmanager
async def local_weather_tool() -> AsyncIterator[BaseTool]:
    transport = StdioTransport(
        command=sys.executable, args=["-m", "trip_planner.server"],
    )
    async with MCPAdapter(Client(transport, timeout=30, init_timeout=30)) as adapter:
        with timed_step("MCP tool discovery"):
            tools = await adapter.list_tools()
        matches = [t for t in tools if t.name == "get_local_weather"]
        if len(matches) != 1:
            raise RuntimeError("MCP server did not expose exactly one get_local_weather tool.")
        yield matches[0]
