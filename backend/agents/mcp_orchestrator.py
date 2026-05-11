"""
mcp_orchestrator.py
───────────────────
MCP-based Multi-Agent Orchestrator
Replaces hardcoded if/else routing in orchestrator.py with dynamic
tool discovery across registered MCP servers.

How it works:
  1. On startup, discovers all tools from all registered MCP servers
  2. When a query arrives, scores it against tool descriptions
  3. Can CHAIN multiple tools for complex queries (e.g. forecast + policy)
  4. Falls back safely to old orchestrator.py if anything goes wrong

Zero changes needed to existing agents — they are just wrapped.
"""

import logging
from typing import Optional

log = logging.getLogger(__name__)

# ── In-memory session history (same format as orchestrator.py) ────────────────
_session_memory: dict = {}
MAX_HISTORY = 6


# ── MCP Server Registry ───────────────────────────────────────────────────────
# Add new agent servers here — nothing else needs changing
def _build_server_registry() -> list[dict]:
    """
    Safely import each MCP server.
    If a server fails to import, it is skipped — others keep working.
    """
    servers = []

    try:
        from backend.agents import mcp_retail_analyst
        servers.append({
            "name":   "retail_analyst_mcp",
            "module": mcp_retail_analyst,
            "tools":  mcp_retail_analyst.get_tools(),
        })
        log.info("[MCP] Registered server: retail_analyst_mcp")
    except Exception as e:
        log.warning(f"[MCP] Could not load mcp_retail_analyst: {e}")

    try:
        from backend.agents import mcp_forecast_insight
        servers.append({
            "name":   "forecast_insight_mcp",
            "module": mcp_forecast_insight,
            "tools":  mcp_forecast_insight.get_tools(),
        })
        log.info("[MCP] Registered server: forecast_insight_mcp")
    except Exception as e:
        log.warning(f"[MCP] Could not load mcp_forecast_insight: {e}")

    try:
        from backend.agents import mcp_product_knowledge
        servers.append({
            "name":   "product_knowledge_mcp",
            "module": mcp_product_knowledge,
            "tools":  mcp_product_knowledge.get_tools(),
        })
        log.info("[MCP] Registered server: product_knowledge_mcp")
    except Exception as e:
        log.warning(f"[MCP] Could not load mcp_product_knowledge: {e}")

    return servers


# Build once at import time
_SERVERS: list[dict] = _build_server_registry()


# ── Tool Discovery ────────────────────────────────────────────────────────────
def discover_tools() -> list[dict]:
    """
    Return all tools across all registered MCP servers.
    This is the MCP 'list tools' call.
    """
    all_tools = []
    for server in _SERVERS:
        for tool in server["tools"]:
            all_tools.append({
                "server":      server["name"],
                "tool_name":   tool["name"],
                "description": tool["description"],
                "parameters":  tool.get("parameters", {}),
                "module":      server["module"],
            })
    return all_tools


# ── Intent → Tool Scoring ─────────────────────────────────────────────────────
# Keywords mapped to tool names for scoring
_TOOL_KEYWORDS: dict[str, list[str]] = {
    "get_forecast": [
        "forecast", "predict", "next week", "next month", "demand",
        "will sell", "stock up", "restock", "how much will", "upcoming",
        "14 day", "7 day", "days ahead", "future", "projection",
    ],
    "analyze_sales": [
        "anomaly", "anomalies", "spike", "unusual", "compare", "vs",
        "best selling", "top category", "performance", "trend",
        "which category", "how did", "last month", "revenue was",
        "highest", "lowest", "sales data", "2023", "total revenue",
    ],
    "search_docs": [
        "return policy", "refund", "exchange", "warranty",
        "what is", "tell me about", "explain", "how does",
        "restocking", "lead time", "price", "product info",
        "policy", "customer", "loyalty", "procedure",
        "mobile", "phone", "smartphone", "samsung", "iphone", "xiaomi", "oppo", "vivo",
        "ram", "gb", "storage", "battery", "camera", "screen", "display",
        "product", "item", "buy", "purchase", "looking for", "want", "find",
        "electronics", "gadget", "device", "accessory", "accessories",
    ],
}

# Queries matching BOTH these sets trigger chaining
_CHAIN_PAIRS = [
    ("get_forecast",  "search_docs"),    # "Should I restock? What's the policy?"
    ("analyze_sales", "get_forecast"),   # "How were sales + what's next week?"
]


def _score_tools(message: str) -> dict[str, int]:
    """Score each tool based on keyword matches in the message."""
    msg    = message.lower()
    scores = {tool: 0 for tool in _TOOL_KEYWORDS}
    for tool, keywords in _TOOL_KEYWORDS.items():
        scores[tool] = sum(1 for kw in keywords if kw in msg)
    return scores


def _select_tools(message: str) -> list[str]:
    """
    Decide which tool(s) to call.
    Returns a list — usually 1 tool, but 2 for complex chained queries.
    """
    scores = _score_tools(message)
    log.info(f"[MCP Orchestrator] Tool scores: {scores}")

    # Check if we should chain two tools
    for tool_a, tool_b in _CHAIN_PAIRS:
        if scores.get(tool_a, 0) >= 1 and scores.get(tool_b, 0) >= 1:
            log.info(f"[MCP Orchestrator] Chaining: {tool_a} → {tool_b}")
            return [tool_a, tool_b]

    # Single best tool
    best       = max(scores, key=scores.get)
    best_score = scores[best]

    if best_score == 0:
        # Default: analyze_sales (same default as old orchestrator)
        log.info("[MCP Orchestrator] No keyword match — defaulting to analyze_sales")
        return ["analyze_sales"]

    return [best]


# ── Tool Execution ────────────────────────────────────────────────────────────
def _find_tool(tool_name: str) -> Optional[dict]:
    """Find a registered tool by name across all servers."""
    for entry in discover_tools():
        if entry["tool_name"] == tool_name:
            return entry
    return None


def _call_tool(tool_name: str, query: str, session_id: str) -> dict:
    """
    Call a single tool safely.
    Always returns a dict — never raises.
    """
    entry = _find_tool(tool_name)
    if entry is None:
        log.warning(f"[MCP Orchestrator] Tool not found: {tool_name}")
        return {
            "status":   "error",
            "tool":     tool_name,
            "response": f"Tool '{tool_name}' is not registered in any MCP server.",
        }

    try:
        result = entry["module"].call_tool(
            tool_name=tool_name,
            args={"query": query, "session_id": session_id},
        )
        return result
    except Exception as e:
        log.error(f"[MCP Orchestrator] Tool '{tool_name}' raised: {e}", exc_info=True)
        return {
            "status":   "error",
            "tool":     tool_name,
            "response": f"Tool '{tool_name}' error: {str(e)}",
        }


# ── Session Memory ────────────────────────────────────────────────────────────
def _get_history(session_id: str) -> list:
    return _session_memory.get(session_id, [])


def _add_to_history(session_id: str, role: str, content: str):
    if session_id not in _session_memory:
        _session_memory[session_id] = []
    _session_memory[session_id].append({"role": role, "content": content})
    # Keep only last MAX_HISTORY turns
    if len(_session_memory[session_id]) > MAX_HISTORY * 2:
        _session_memory[session_id] = _session_memory[session_id][-(MAX_HISTORY * 2):]


# ── Main Entry Point ──────────────────────────────────────────────────────────
def run(message: str, session_id: Optional[str] = None) -> dict:
    """
    MCP Orchestrator main entry point.
    Same signature as orchestrator.run() — drop-in replacement.
    Falls back to old orchestrator if MCP servers are all unavailable.
    """
    session_id = session_id or "default"
    log.info(f"[MCP Orchestrator] session={session_id}  msg='{message[:80]}'")

    # ── Safety: if no MCP servers loaded, fall back to old orchestrator ───────
    if not _SERVERS:
        log.warning("[MCP Orchestrator] No MCP servers available — falling back to orchestrator.py")
        try:
            from backend.agents.orchestrator import run as legacy_run
            return legacy_run(message=message, session_id=session_id)
        except Exception as e:
            return {
                "session_id": session_id,
                "message":    message,
                "agent":      "fallback_error",
                "response":   f"All agent systems unavailable: {str(e)}",
                "status":     "error",
                "sources":    [],
                "mcp":        False,
            }

    # ── Select tools ──────────────────────────────────────────────────────────
    tools_to_call = _select_tools(message)

    # ── Save user message ─────────────────────────────────────────────────────
    _add_to_history(session_id, "user", message)

    # ── Execute tools (with chaining support) ─────────────────────────────────
    results      = []
    agents_used  = []
    all_sources  = []
    final_status = "success"

    for tool_name in tools_to_call:
        result = _call_tool(tool_name, message, session_id)
        results.append(result)

        agent_name = result.get("agent", tool_name)
        if agent_name not in agents_used:
            agents_used.append(agent_name)

        if result.get("status") == "error":
            final_status = "partial" if len(tools_to_call) > 1 else "error"

        sources = result.get("sources", [])
        all_sources.extend([s for s in sources if s not in all_sources])

    # ── Merge responses if chained ────────────────────────────────────────────
    if len(results) == 1:
        final_response = results[0].get("response", "No response.")
        primary_agent  = results[0].get("agent", tools_to_call[0])
    else:
        # Combine both responses with a clear separator
        parts = []
        for r in results:
            agent_label = r.get("agent", "agent").replace("_", " ").title()
            response    = r.get("response", "")
            if response and not response.startswith("Error"):
                parts.append(f"**{agent_label}:**\n{response}")

        if parts:
            final_response = "\n\n---\n\n".join(parts)
        else:
            # All tools failed — use the last error message
            final_response = results[-1].get("response", "Could not process request.")

        primary_agent = agents_used[0] if agents_used else "mcp_orchestrator"

    # ── Save agent response to history ────────────────────────────────────────
    _add_to_history(session_id, "agent", final_response)
    history = _get_history(session_id)

    # ── Build response (same shape as orchestrator.py for frontend compat) ────
    return {
        "session_id":         session_id,
        "message":            message,
        "agent":              primary_agent,
        "response":           final_response,
        "status":             final_status,
        "sources":            all_sources,
        "conversation_turns": len(history) // 2,
        "phase":              "4 of 6 — MCP Multi-Agent Orchestration active",
        # MCP-specific metadata
        "mcp": True,
        "mcp_tools_called":   tools_to_call,
        "mcp_agents_used":    agents_used,
        "mcp_chained":        len(tools_to_call) > 1,
        "mcp_servers_active": [s["name"] for s in _SERVERS],
    }


def clear_session(session_id: str):
    """Clear conversation memory — same API as orchestrator.py."""
    if session_id in _session_memory:
        del _session_memory[session_id]
        log.info(f"[MCP Orchestrator] Cleared session: {session_id}")