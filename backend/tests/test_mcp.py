"""
test_mcp.py
───────────
Tests for the MCP orchestration layer.
Run from project root:
    pytest backend/tests/test_mcp.py -v

These tests check MCP wiring ONLY — they do NOT call Azure OpenAI,
so they work offline and never cost API credits.
"""

import sys
from pathlib import Path

# Make sure imports work from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


# ── 1. Server imports ─────────────────────────────────────────────────────────
def test_mcp_servers_import():
    """All 3 MCP server modules must import without errors."""
    from backend.agents import mcp_retail_analyst
    from backend.agents import mcp_forecast_insight
    from backend.agents import mcp_product_knowledge
    assert mcp_retail_analyst is not None
    assert mcp_forecast_insight is not None
    assert mcp_product_knowledge is not None


# ── 2. Tool manifests ─────────────────────────────────────────────────────────
def test_retail_analyst_tools():
    from backend.agents.mcp_retail_analyst import get_tools
    tools = get_tools()
    assert isinstance(tools, list)
    assert len(tools) == 1
    assert tools[0]["name"] == "analyze_sales"
    assert "description" in tools[0]
    assert "parameters" in tools[0]


def test_forecast_insight_tools():
    from backend.agents.mcp_forecast_insight import get_tools
    tools = get_tools()
    assert isinstance(tools, list)
    assert len(tools) == 1
    assert tools[0]["name"] == "get_forecast"


def test_product_knowledge_tools():
    from backend.agents.mcp_product_knowledge import get_tools
    tools = get_tools()
    assert isinstance(tools, list)
    assert len(tools) == 1
    assert tools[0]["name"] == "search_docs"


# ── 3. MCP orchestrator import + tool discovery ───────────────────────────────
def test_mcp_orchestrator_imports():
    from backend.agents import mcp_orchestrator
    assert hasattr(mcp_orchestrator, "run")
    assert hasattr(mcp_orchestrator, "clear_session")
    assert hasattr(mcp_orchestrator, "discover_tools")


def test_tool_discovery_returns_list():
    from backend.agents.mcp_orchestrator import discover_tools
    tools = discover_tools()
    assert isinstance(tools, list)
    # At least 3 tools (one per server)
    assert len(tools) >= 3


def test_tool_discovery_has_required_fields():
    from backend.agents.mcp_orchestrator import discover_tools
    for tool in discover_tools():
        assert "server"      in tool, f"Missing 'server' in {tool}"
        assert "tool_name"   in tool, f"Missing 'tool_name' in {tool}"
        assert "description" in tool, f"Missing 'description' in {tool}"
        assert "module"      in tool, f"Missing 'module' in {tool}"


# ── 4. Tool selection / intent routing ───────────────────────────────────────
def test_intent_routing_forecast():
    from backend.agents.mcp_orchestrator import _select_tools
    tools = _select_tools("What is the forecast for Electronics next week?")
    assert "get_forecast" in tools


def test_intent_routing_analyst():
    from backend.agents.mcp_orchestrator import _select_tools
    tools = _select_tools("Which category had the highest revenue in 2023?")
    assert "analyze_sales" in tools


def test_intent_routing_knowledge():
    from backend.agents.mcp_orchestrator import _select_tools
    tools = _select_tools("What is the return policy for Electronics?")
    assert "search_docs" in tools


def test_intent_routing_default():
    """Completely unrelated query should still return a valid tool."""
    from backend.agents.mcp_orchestrator import _select_tools
    tools = _select_tools("hello")
    assert isinstance(tools, list)
    assert len(tools) >= 1


def test_intent_routing_chaining():
    """A query mentioning both forecast and policy should chain 2 tools."""
    from backend.agents.mcp_orchestrator import _select_tools
    tools = _select_tools(
        "Should I restock Electronics next week? Also what is the restock policy?"
    )
    assert len(tools) == 2


# ── 5. Bad tool name handled safely ──────────────────────────────────────────
def test_unknown_tool_name_returns_error_dict():
    from backend.agents.mcp_retail_analyst import call_tool
    result = call_tool("nonexistent_tool", {"query": "test"})
    assert isinstance(result, dict)
    assert result["status"] == "error"
    assert "Unknown tool" in result["response"]


def test_empty_query_returns_error_dict():
    from backend.agents.mcp_retail_analyst import call_tool
    result = call_tool("analyze_sales", {"query": ""})
    assert isinstance(result, dict)
    assert result["status"] == "error"


# ── 6. Session memory ─────────────────────────────────────────────────────────
def test_clear_session_does_not_crash():
    from backend.agents.mcp_orchestrator import clear_session
    # Should not raise even for non-existent session
    clear_session("nonexistent-session-xyz")


def test_session_memory_isolated():
    """Two different session IDs must not share history."""
    from backend.agents import mcp_orchestrator
    mcp_orchestrator._session_memory["sess_a"] = [{"role": "user", "content": "hello"}]
    mcp_orchestrator._session_memory["sess_b"] = []
    assert mcp_orchestrator._session_memory["sess_a"] != mcp_orchestrator._session_memory["sess_b"]
    # Cleanup
    del mcp_orchestrator._session_memory["sess_a"]
    del mcp_orchestrator._session_memory["sess_b"]


# ── 7. MCP response shape ─────────────────────────────────────────────────────
def test_mcp_response_has_required_keys(monkeypatch):
    """
    Monkeypatch the agent calls so we don't hit Azure OpenAI.
    Just verify the MCP orchestrator produces the right response shape.
    """
    from backend.agents import mcp_orchestrator

    # Patch _call_tool to return a fake successful result
    def fake_call_tool(tool_name, query, session_id):
        return {
            "agent":    "retail_analyst",
            "response": "Mocked response for testing.",
            "status":   "success",
            "sources":  [],
        }

    monkeypatch.setattr(mcp_orchestrator, "_call_tool", fake_call_tool)

    result = mcp_orchestrator.run(
        message="Which category had the highest revenue?",
        session_id="test-session-001",
    )

    assert isinstance(result, dict)
    # Must match the shape the frontend expects
    assert "session_id"   in result
    assert "message"      in result
    assert "agent"        in result
    assert "response"     in result
    assert "status"       in result
    assert "sources"      in result
    # MCP-specific fields
    assert result.get("mcp") is True
    assert "mcp_tools_called" in result
    assert "mcp_agents_used"  in result
    assert "mcp_chained"      in result