"""
mcp_retail_analyst.py
─────────────────────
MCP Server — Retail Analyst Agent
Wraps the existing retail_analyst.run() as a discoverable MCP tool.

Run standalone (for testing):
    python -m backend.agents.mcp_retail_analyst

The orchestrator imports this as a module — no subprocess needed.
"""

import logging
from typing import Any

log = logging.getLogger(__name__)

# ── Tool registry (MCP-style) ─────────────────────────────────────────────────
# Each tool is a dict: { name, description, parameters, handler }
# The orchestrator calls handler(**args) and gets back a plain dict.

TOOLS = [
    {
        "name": "analyze_sales",
        "description": (
            "Analyse retail sales data, revenue trends, category performance, "
            "and anomalies for Beauty, Clothing, and Electronics. "
            "Use for questions about past sales, comparisons, best/worst categories, "
            "anomaly flags, and overall business performance."
        ),
        "parameters": {
            "query": {
                "type": "string",
                "description": "The analyst question in plain English",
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
    Always returns a dict — never raises, so callers stay safe.
    """
    if tool_name != "analyze_sales":
        return {
            "status": "error",
            "agent": "retail_analyst_mcp",
            "response": f"Unknown tool '{tool_name}' on retail_analyst server.",
        }

    query      = args.get("query", "")
    session_id = args.get("session_id", "")

    if not query.strip():
        return {
            "status": "error",
            "agent": "retail_analyst_mcp",
            "response": "No query provided to analyze_sales tool.",
        }

    try:
        # ── Delegate to existing agent — zero changes to retail_analyst.py ──
        from backend.agents import retail_analyst
        result = retail_analyst.run(query=query, session_id=session_id)
        result["tool"]   = "analyze_sales"
        result["server"] = "retail_analyst_mcp"
        return result

    except Exception as e:
        log.error(f"[MCP:retail_analyst] call_tool failed: {e}", exc_info=True)
        return {
            "status":   "error",
            "agent":    "retail_analyst_mcp",
            "tool":     "analyze_sales",
            "response": f"Retail Analyst tool error: {str(e)}",
        }


def get_tools() -> list[dict]:
    """Return the tool manifest — used by the MCP orchestrator for discovery."""
    return TOOLS