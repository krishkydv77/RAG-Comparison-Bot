from mcp.tool import tool_list_documents, tool_keyword_search, tool_system_stats
from telemetry.latency import log_step

class MCPClient:
    """Lightweight MCP client wrapper invoking registered MCP tools."""

    def call_tool(self, tool_name: str, **kwargs) -> dict:
        log_step("mcp_module/client.py", "call_tool", f"Invoking MCP tool: {tool_name}", extra=str(kwargs))
        if tool_name == "list_documents":
            return tool_list_documents()
        if tool_name == "keyword_search":
            return tool_keyword_search(kwargs.get("keyword", ""), kwargs.get("max_hits", 5))
        if tool_name == "system_stats":
            return tool_system_stats()
        return {"error": f"Unknown tool: {tool_name}"}