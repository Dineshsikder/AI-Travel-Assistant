from __future__ import annotations

import os
import json
import subprocess
import sys
from pathlib import Path
from typing import List


def call_mcp_tool(name: str, arguments: dict) -> dict:
    """Call a tool through the local MCP-compatible stdio server."""
    server = Path(__file__).with_name("mcp_server.py")
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    try:
        result = subprocess.run(
            [sys.executable, str(server)],
            input=json.dumps(request) + "\n",
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
        response = json.loads(result.stdout.strip().splitlines()[-1])
        if "error" in response:
            return {"ok": False, "source": "MCP", "error": response["error"].get("message", "Tool failed")}
        return {"ok": True, **response.get("result", {})}
    except Exception as exc:
        return {"ok": False, "source": "MCP", "error": f"MCP tool unavailable: {exc}"}


def get_weather_forecast(city: str, days: int = 3, start_date: str | None = None) -> str:
    """Retrieve a current forecast through the MCP weather tool."""
    arguments = {"city": city or os.getenv("CITY", "Singapore"), "days": days}
    if start_date:
        arguments["start_date"] = start_date
    return json.dumps(call_mcp_tool("weather_forecast", arguments))


def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Retrieve a current exchange rate through the MCP currency tool."""
    return json.dumps(call_mcp_tool("currency_convert", {
        "amount": amount,
        "from_currency": from_currency,
        "to_currency": to_currency,
    }))


def detect_tool_intent(query: str) -> List[str]:
    lower = query.lower()
    tools = []
    if any(word in lower for word in ["weather", "forecast", "rain", "sunny", "cloudy", "temperature", "humidity", "tomorrow", "next days", "next week"]):
        tools.append("weather")
    if any(word in lower for word in ["currency", "convert", "exchange rate", "how much", "sgd to", "inr to", "usd to", "eur to", "gbp to", "aud to", "jpy to"]):
        tools.append("currency")
    return tools
