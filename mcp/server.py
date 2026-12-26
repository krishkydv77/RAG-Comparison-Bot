from mcp.server.fastmcp import FastMCP
from mcp.tool import tool_list_documents, tool_keyword_search, tool_system_stats

mcp = FastMCP("RAG-Comparison-MCP-Server")

@mcp.tool()
def list_documents() -> dict:
    """List PDF and Markdown files in the data folder."""
    return tool_list_documents()

@mcp.tool()
def keyword_search(keyword: str, max_hits: int = 5) -> dict:
    """Search exact keyword matches in Markdown knowledge base files."""
    return tool_keyword_search(keyword, max_hits)

@mcp.tool()
def system_stats() -> dict:
    """Return runtime stats and log file size."""
    return tool_system_stats()

if __name__ == "__main__":
    mcp.run()