from __future__ import annotations

import ast
import datetime as dt
import math
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
import pandas as pd


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters_schema: str
    when_to_use: str
    requires_csv: bool = False


TOOL_SPECS: dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Search and filter rows in CSV files inside the knowledge folder (by keyword, column value, or part/item ID).",
        parameters_schema='{"filename": "optional csv filename", "query": "search text or part number", "column": "optional column name", "limit": 10}',
        when_to_use="Attach ONLY when the document folder contains .csv files and the user needs structured table lookup, filtering, prices, stock, or catalogue records.",
        requires_csv=True,
    ),
    "calculator": ToolSpec(
        name="calculator",
        description="Evaluate exact arithmetic expressions (+, -, *, /, **, %, round, min, max, sum, abs).",
        parameters_schema='{"expression": "arithmetic expression e.g. (145.50 * 4) * 1.12"}',
        when_to_use="Attach ONLY when the brief involves arithmetic, totals, discounts, unit conversions, taxes, lead-time math, or cost calculations.",
    ),
    "open_meteo_weather": ToolSpec(
        name="open_meteo_weather",
        description="Fetch live current weather and short-term forecast for a city/port via Open-Meteo keyless HTTP API.",
        parameters_schema='{"location": "city or port name, e.g. Singapore or Rotterdam"}',
        when_to_use="Attach ONLY when the brief explicitly asks for weather, sea conditions, temperature, wind, or forecasts.",
    ),
    "current_date": ToolSpec(
        name="current_date",
        description="Return the current local date, day of week, and optionally compute a future/past date offset by N days.",
        parameters_schema='{"offset_days": 0}',
        when_to_use="Attach ONLY when the brief asks date-relative questions (e.g. today's date, deadlines, delivery ETA dates, expiring policies relative to today).",
    ),
}


_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "ceil": math.ceil,
    "floor": math.floor,
}


def _eval_ast(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return _SAFE_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return _SAFE_UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.List):
        return [_eval_ast(elt) for elt in node.elts]  # type: ignore[return-value]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast(elt) for elt in node.elts)  # type: ignore[return-value]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Unsupported function: {node.func.id}")
        args = [_eval_ast(a) for a in node.args]
        return fn(*args)
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def run_calculator(expression: str) -> dict[str, Any]:
    expr = str(expression).strip().replace(",", "")
    if not expr:
        return {"ok": False, "error": "Empty expression"}
    try:
        tree = ast.parse(expr, mode="eval")
        val = _eval_ast(tree)
        if isinstance(val, float):
            val = round(val, 6)
        return {"ok": True, "expression": expr, "result": val}
    except Exception as exc:
        return {"ok": False, "expression": expr, "error": str(exc)}


def run_csv_lookup(
    docs_folder: str,
    query: str = "",
    filename: str | None = None,
    column: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    root = Path(docs_folder)
    csv_files = sorted(root.rglob("*.csv"))
    if not csv_files:
        return {"ok": False, "error": "No CSV files found in document folder."}

    if filename:
        matched = [f for f in csv_files if f.name.lower() == filename.lower()]
        if matched:
            csv_files = matched

    limit = max(1, min(int(limit or 10), 25))
    q = (query or "").strip().lower()
    terms = [t for t in q.replace(",", " ").split() if t]
    results: list[dict[str, Any]] = []

    for fp in csv_files:
        df = pd.read_csv(fp)
        cols = list(df.columns)
        target_cols = [c for c in cols if column and c.lower() == column.lower()] or cols

        scored_rows: list[tuple[int, dict[str, Any]]] = []
        for _, row in df.iterrows():
            row_dict = {str(k): (None if pd.isna(row[k]) else row[k]) for k in cols}
            if not terms:
                scored_rows.append((1, row_dict))
                continue
            haystack = " ".join(str(row_dict.get(c, "")) for c in target_cols).lower()
            hits = sum(1 for t in terms if t in haystack)
            if hits > 0:
                scored_rows.append((hits, row_dict))

        scored_rows.sort(key=lambda x: -x[0])
        if scored_rows:
            results.append(
                {
                    "filename": fp.name,
                    "columns": [str(c) for c in cols],
                    "matched_count": len(scored_rows),
                    "rows": [r for _, r in scored_rows[:limit]],
                }
            )

    if not results:
        return {
            "ok": True,
            "query": query,
            "matched_count": 0,
            "rows": [],
            "note": "No rows matched the query.",
        }
    return {"ok": True, "query": query, "files": results}


def run_current_date(offset_days: int = 0) -> dict[str, Any]:
    now = dt.datetime.now()
    target = now + dt.timedelta(days=int(offset_days or 0))
    return {
        "ok": True,
        "today_iso": now.strftime("%Y-%m-%d"),
        "today_weekday": now.strftime("%A"),
        "offset_days": int(offset_days or 0),
        "target_date_iso": target.strftime("%Y-%m-%d"),
        "target_weekday": target.strftime("%A"),
    }


def run_open_meteo_weather(location: str) -> dict[str, Any]:
    loc = (location or "").strip()
    if not loc:
        return {"ok": False, "error": "Location is required."}
    try:
        with httpx.Client(timeout=8.0) as client:
            geo = client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": loc, "count": 1, "language": "en", "format": "json"},
            )
            geo.raise_for_status()
            gdata = geo.json()
            hits = gdata.get("results") or []
            if not hits:
                return {"ok": False, "error": f"Location not found: {loc}"}
            place = hits[0]
            lat, lon = place["latitude"], place["longitude"]

            wx = client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                    "forecast_days": 3,
                    "timezone": "auto",
                },
            )
            wx.raise_for_status()
            wdata = wx.json()
            return {
                "ok": True,
                "resolved_location": f"{place.get('name')}, {place.get('country', '')}".strip(", "),
                "latitude": lat,
                "longitude": lon,
                "current": wdata.get("current", {}),
                "daily": wdata.get("daily", {}),
            }
    except Exception as exc:
        return {"ok": False, "error": f"Weather API call failed: {exc}"}


def execute_tool(name: str, args: dict[str, Any], docs_folder: str) -> dict[str, Any]:
    if name == "csv_lookup":
        return run_csv_lookup(
            docs_folder=docs_folder,
            query=str(args.get("query", "")),
            filename=args.get("filename"),
            column=args.get("column"),
            limit=int(args.get("limit", 10) or 10),
        )
    if name == "calculator":
        return run_calculator(str(args.get("expression", "")))
    if name == "current_date":
        return run_current_date(int(args.get("offset_days", 0) or 0))
    if name == "open_meteo_weather":
        return run_open_meteo_weather(str(args.get("location", "")))
    return {"ok": False, "error": f"Unknown tool: {name}"}


def format_tools_for_prompt(tool_names: list[str]) -> str:
    if not tool_names:
        return "No external tools are attached."
    lines: list[str] = []
    for name in tool_names:
        spec = TOOL_SPECS.get(name)
        if spec:
            lines.append(
                f"- {spec.name}: {spec.description}\n  Args JSON schema: {spec.parameters_schema}"
            )
    return "\n".join(lines)
