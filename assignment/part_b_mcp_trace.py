"""
Part B - Trace MCP tool calls over raw JSON-RPC (stdio)

    uv run python assignment/part_b_mcp_trace.py

Walks the whole MCP lifecycle by hand and records every message on the wire:

    CLIENT -> SERVER   initialize                 (request, id=1)
    SERVER -> CLIENT   initialize result          (protocolVersion, capabilities, serverInfo)
    CLIENT -> SERVER   notifications/initialized  (notification: no id, no reply)
    CLIENT -> SERVER   tools/list                 (discovery: what tools + JSON schemas)
    CLIENT -> SERVER   tools/call search          (invocation of tool #1)
    CLIENT -> SERVER   tools/call list_documents  (invocation of tool #2)
    CLIENT -> SERVER   tools/call get_document    (invocation of tool #3)
    CLIENT -> SERVER   tools/call no_such_tool    (error path)

The transcript (long strings shortened = "sanitized") is saved to
assignment/outputs/part_b_mcp_trace.json for the report.
"""

import json
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).parent / "outputs" / "part_b_mcp_trace.json"
PROTOCOL_VERSION = "2025-06-18"
transcript: list[dict] = []


def sanitize(obj, max_len: int = 160):
    """Shorten long strings so the trace fits in a report."""
    if isinstance(obj, str):
        return obj if len(obj) <= max_len else obj[:max_len] + f"... [{len(obj)} chars]"
    if isinstance(obj, dict):
        return {k: sanitize(v, max_len) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v, max_len) for v in obj]
    return obj


def send(proc, msg: dict, label: str) -> None:
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    transcript.append({"step": label, "direction": "client -> server", "message": sanitize(msg)})
    print(f"\n>>> {label}\n{json.dumps(sanitize(msg), indent=2)}")


def receive(proc, label: str) -> dict:
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("server closed the connection")
    msg = json.loads(line)
    transcript.append({"step": label, "direction": "server -> client", "message": sanitize(msg)})
    print(f"\n<<< {label}\n{json.dumps(sanitize(msg), indent=2)}")
    return msg


def call(proc, req_id: int, name: str, arguments: dict) -> dict:
    send(proc, {"jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                "params": {"name": name, "arguments": arguments}}, f"tools/call {name}")
    return receive(proc, f"tools/call {name} result")


def main() -> None:
    # Same interpreter (the project venv) runs the server as a child process.
    proc = subprocess.Popen(
        [sys.executable, "-m", "server.main"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8",
    )
    try:
        # 1. Initialization handshake
        send(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": PROTOCOL_VERSION, "capabilities": {},
            "clientInfo": {"name": "assignment-raw-client", "version": "1.0"}}}, "initialize")
        receive(proc, "initialize result")
        send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"},
             "notifications/initialized (no reply expected)")

        # 2. Discovery
        send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, "tools/list")
        tools = receive(proc, "tools/list result")["result"]["tools"]
        print("\n=== tools discovered:", [t["name"] for t in tools])

        # 3. Invocation of several tools
        call(proc, 3, "search", {"query": "can I bring a dog", "top_k": 1})
        call(proc, 4, "list_documents", {})
        call(proc, 5, "get_document", {"name": "hours_access.txt"})

        # 4. Error path: a tool that does not exist
        call(proc, 6, "no_such_tool", {})
    finally:
        proc.stdin.close()
        proc.wait(timeout=15)

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(transcript, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT}")


if __name__ == "__main__":
    main()
