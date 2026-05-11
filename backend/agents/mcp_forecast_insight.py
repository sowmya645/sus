"""
mcp_forecast_insight.py
───────────────────────
MCP Server — Forecast Insight Agent
Wraps forecast_insight.run() as a discoverable MCP tool.
"""

import logging

log = logging.getLogger(__name__)

TOOLS = [
    {
        "name": "get_forecast",
        "description": (
            "Run XGBoost demand forecasts for Beauty, Clothing, or Electronics. "
            "Returns predicted daily revenue for next 7 or 14 days and gives "
            "stock/restock recommendations. Use for questions about future demand, "
            "upcoming revenue, or whether to stock up on a category."
        ),
        "parameters": {
            "query": {
                "type": "string",
                "description": "Forecasting question in plain English (mention category and days if known)",
                "required": True,
            },
            "session_id": {
                "type": "string",
                "description": "Optional session ID for logging",
                "required": False,
            },
        },
    }
]


def call_tool(tool_name: str, args: dict) -> dict:
    """
    Entry point called by the MCP orchestrator.
    Always returns a dict — never raises.
    """
    if tool_name != "get_forecast":
        return {
            "status":   "error",
            "agent":    "forecast_insight_mcp",
            "response": f"Unknown tool '{tool_name}' on forecast_insight server.",
        }

    query      = args.get("query", "")
    session_id = args.get("session_id", "")

    if not query.strip():
        return {
            "status":   "error",
            "agent":    "forecast_insight_mcp",
            "response": "No query provided to get_forecast tool.",
        }

    try:
        from backend.agents import forecast_insight
        result = forecast_insight.run(query=query, session_id=session_id)
        result["tool"]   = "get_forecast"
        result["server"] = "forecast_insight_mcp"
        return result

    except Exception as e:
        log.error(f"[MCP:forecast_insight] call_tool failed: {e}", exc_info=True)
        return {
            "status":   "error",
            "agent":    "forecast_insight_mcp",
            "tool":     "get_forecast",
            "response": f"Forecast tool error: {str(e)}",
        }


def get_tools() -> list[dict]:
    return TOOLS