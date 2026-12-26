import os
from datetime import datetime
from rag.loaders import load_all
from telemetry.latency import log_step, Timer

DATA_DIR = "data"

def tool_list_documents() -> dict:
    """Tool 1: List all documents available inside data/ folder."""
    with Timer() as t:
        files = []
        if os.path.exists(DATA_DIR):
            for fname in os.listdir(DATA_DIR):
                fpath = os.path.join(DATA_DIR, fname)
                if os.path.isfile(fpath):
                    files.append({"name": fname, "size_bytes": os.path.getsize(fpath)})
    log_step("mcp_module/tools.py", "tool_list_documents", "Listed data files", latency_ms=t.elapsed_ms)
    return {"files": files, "count": len(files)}


def tool_keyword_search(keyword: str, max_hits: int = 5) -> dict:
    """Tool 2: Exact keyword search inside all readable files in data/."""
    with Timer() as t:
        hits = []
        for path, sections in load_all():
            for label, text in sections:
                for line in text.splitlines():
                    if len(hits) < max_hits and keyword.lower() in line.lower():
                        hits.append({"file": path.name, "line": label, "text": line.strip()[:220]})
    log_step("mcp_module/tools.py", "tool_keyword_search", f"Keyword='{keyword}'", latency_ms=t.elapsed_ms, extra=f"hits={len(hits)}")
    return {"keyword": keyword, "hits": hits}


def tool_system_stats() -> dict:
    """Tool 3: Current server time and log file size."""
    with Timer() as t:
        log_path = os.path.join("log", "log.md")
        log_size = os.path.getsize(log_path) if os.path.exists(log_path) else 0
    log_step("mcp_module/tools.py", "tool_system_stats", "Fetched system stats", latency_ms=t.elapsed_ms)
    return {
        "timestamp": datetime.now().isoformat(),
        "log_file_bytes": log_size,
        "data_dir_exists": os.path.exists(DATA_DIR),
    }