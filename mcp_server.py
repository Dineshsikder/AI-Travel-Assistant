"""Small MCP-compatible stdio server for weather and currency tools."""

import json
import sys
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def _get_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": "AI-Travel-Planning-Assistant/1.0"})
    with urlopen(request, timeout=12) as response:
        return json.loads(response.read().decode("utf-8"))


def weather_forecast(city: str, days: int = 3, start_date: str | None = None) -> dict:
    location = _get_json(f"https://geocoding-api.open-meteo.com/v1/search?{urlencode({'name': city, 'count': 1, 'language': 'en', 'format': 'json'})}")
    results = location.get("results", [])
    if not results:
        raise ValueError(f"I could not locate the destination '{city}'.")
    place = results[0]
    days = max(1, min(int(days), 16))
    params = {
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
        "timezone": "Asia/Singapore",
    }
    if start_date:
        start = datetime.strptime(start_date, "%Y-%m-%d").date()
        params["start_date"] = start.isoformat()
        params["end_date"] = (start + timedelta(days=days - 1)).isoformat()
    else:
        params["forecast_days"] = days
    params = urlencode(params)
    data = _get_json(f"https://api.open-meteo.com/v1/forecast?{params}")
    daily = data.get("daily", {})
    conditions = []
    for index, date in enumerate(daily.get("time", [])):
        conditions.append({
            "date": date,
            "high_c": daily["temperature_2m_max"][index],
            "low_c": daily["temperature_2m_min"][index],
            "rain_chance_pct": daily["precipitation_probability_max"][index],
            "weather_code": daily["weather_code"][index],
        })
    return {"source": "MCP Weather Tool (Open-Meteo)", "retrieved_at": datetime.now(timezone.utc).isoformat(), "city": place.get("name", city), "country": place.get("country", ""), "current": data.get("current", {}), "conditions": conditions}


def currency_convert(amount: float, from_currency: str, to_currency: str) -> dict:
    from_code = from_currency.upper()
    to_code = to_currency.upper()
    if from_code == to_code:
        return {"source": "MCP Currency Tool", "amount": amount, "from_currency": from_code, "to_currency": to_code, "converted_amount": amount, "rate_used": 1.0}
    data = _get_json(f"https://api.frankfurter.app/latest?from={from_code}&to={to_code}")
    rate = data["rates"][to_code]
    return {"source": "MCP Currency Tool (Frankfurter)", "retrieved_at": datetime.now(timezone.utc).isoformat(), "amount": amount, "from_currency": from_code, "to_currency": to_code, "converted_amount": round(float(amount) * rate, 2), "rate_used": rate}


TOOLS = {
    "weather_forecast": weather_forecast,
    "currency_convert": currency_convert,
}


def handle(request: dict) -> dict:
    method = request.get("method")
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": request.get("id"), "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "travel-mcp-server", "version": "1.0.0"}}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": request.get("id"), "result": {"tools": [{"name": "weather_forecast", "description": "Get current and daily weather for a destination.", "inputSchema": {"type": "object"}}, {"name": "currency_convert", "description": "Convert currencies using current exchange rates.", "inputSchema": {"type": "object"}}]}}
    if method == "tools/call":
        params = request.get("params", {})
        try:
            return {"jsonrpc": "2.0", "id": request.get("id"), "result": TOOLS[params["name"]](**params.get("arguments", {}))}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": request.get("id"), "error": {"code": -32000, "message": str(exc)}}
    return {"jsonrpc": "2.0", "id": request.get("id"), "error": {"code": -32601, "message": f"Unknown method: {method}"}}


for line in sys.stdin:
    if line.strip():
        print(json.dumps(handle(json.loads(line))), flush=True)