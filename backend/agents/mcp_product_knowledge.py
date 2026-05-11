"""
mcp_product_knowledge.py
────────────────────────
MCP Server — Product Knowledge Agent
Wraps product_knowledge.run() as a discoverable MCP tool.
"""

import logging

log = logging.getLogger(__name__)

TOOLS = [
    {
        "name": "search_docs",
        "description": (
            "Search the retail knowledge base using RAG (FAISS + HuggingFace embeddings). "
            "Covers return policies, warranties, product info, restocking guides, "
            "loyalty programs, and store operations. Use for policy questions, "
            "product details, or anything needing document retrieval."
        ),
        "parameters": {
            "query": {
                "type": "string",
                "description": "The knowledge base question in plain English",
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
    if tool_name != "search_docs":
        return {
            "status":   "error",
            "agent":    "product_knowledge_mcp",
            "response": f"Unknown tool '{tool_name}' on product_knowledge server.",
        }

    query      = args.get("query", "")
    session_id = args.get("session_id", "")

    if not query.strip():
        return {
            "status":   "error",
            "agent":    "product_knowledge_mcp",
            "response": "No query provided to search_docs tool.",
        }

    try:
        from backend.agents import product_knowledge
        result = product_knowledge.run(query=query, session_id=session_id)
        result["tool"]   = "search_docs"
        result["server"] = "product_knowledge_mcp"
        return result

    except Exception as e:
        log.error(f"[MCP:product_knowledge] call_tool failed: {e}", exc_info=True)
        return {
            "status":   "error",
            "agent":    "product_knowledge_mcp",
            "tool":     "search_docs",
            "response": f"Product Knowledge tool error: {str(e)}",
        }


def get_tools() -> list[dict]:
    return TOOLS