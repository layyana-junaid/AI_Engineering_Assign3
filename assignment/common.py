"""Shared helpers for Parts C and D: MCP connection + Ollama tool format."""

import os
import re
import subprocess
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")

# The MCP server is started as a child process with the same interpreter
# (the project venv), and spoken to over stdio.
SERVER = StdioServerParameters(
    command=sys.executable,
    args=["-m", "server.main"],
    env=dict(os.environ),
)


@asynccontextmanager
async def mcp_session():
    """Start the MCP server, run the initialize handshake, yield the session."""
    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


def to_ollama_format(tools) -> list[dict]:
    """MCP tool definitions (tools/list) -> the function-calling format Ollama expects."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in tools
    ]


def result_text(result) -> str:
    """Join the text blocks of an MCP CallToolResult."""
    return "\n".join(getattr(c, "text", str(c)) for c in result.content)


def best_distance(search_output: str) -> float | None:
    """Smallest 'distance: x.xx' in the search tool's output, or None."""
    found = [float(x) for x in re.findall(r"distance: ([0-9.]+)", search_output)]
    return min(found) if found else None


def short(text: str, n: int = 300) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + " ..."
