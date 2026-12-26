import json
import queue
import threading
from contextvars import copy_context
from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from db import init_db, save_query_log
from logger import pipeline_logger
from rag.rag import run_simple_rag
from rag.agenticrag import run_agentic_rag
from rag.graphrag import run_graph_rag
from rag.compersionrag import run_comparison_rag
from rag.vectorlessrag import run_vectorless_rag
from rag.llm import token_sink
from rag.vector_store import get_reranker
from files import router as files_router, reindex
from telemetry.latency import log_step
app = FastAPI(title="RAG Comparison Bot")
app.include_router(files_router)

@app.on_event("startup")
def startup_event():
    with pipeline_logger.request("STARTUP"):
        init_db()
        get_reranker()  # pehli query ki latency me model load na jude
        reindex()

class QueryRequest(BaseModel):
    query: str
    mode: str = "comparison_rag"  # simple_rag | agentic_rag | graph_rag | vectorless_rag | comparison_rag
    model_fast: str | None = None
    model_large: str | None = None

@app.get("/")
def get_ui():
    return FileResponse("index.html")

SINGLE_MODES = {"simple_rag": (run_simple_rag, "model_fast"),"agentic_rag": (run_agentic_rag, "model_fast"),
    "graph_rag": (run_graph_rag, "model_large"),"vectorless_rag": (run_vectorless_rag, "model_fast"),}

def handle_query(req: QueryRequest) -> dict:
    mode = req.mode if req.mode in SINGLE_MODES else "comparison_rag"
    with pipeline_logger.request(mode, req.query):
        try:
            if mode == "comparison_rag":
                res = run_comparison_rag(req.query, model_fast=req.model_fast, model_large=req.model_large)
                save_query_log({
                    "mode": "comparison_rag",
                    "model": "multi",
                    "query": req.query,
                    "answer": res["answer"],
                    "latency_ms": res["total_latency_ms"],
                    "cost_inr": res["total_cost_inr"],})
            else:
                runner, model_field = SINGLE_MODES[mode]
                with pipeline_logger.mode(mode):
                    res = runner(req.query, model=getattr(req, model_field))
                    res["e2e_ttft_ms"] = pipeline_logger.e2e_ttft_ms()
                    pipeline_logger.add_summary(res)
                    save_query_log({**res, "query": req.query})
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            log_step("main.py", "handle_query", "request_failed", extra=error, status="ERROR")
            raise HTTPException(status_code=502, detail=error)
    return res

@app.post("/api/ask")
def ask(req: QueryRequest):
    return handle_query(req)

@app.post("/api/ask/stream")
def ask_stream(req: QueryRequest):
    """Answer token-by-token (NDJSON); aakhir me wahi result jo /api/ask deta hai."""
    events: queue.Queue = queue.Queue()
    def worker():
        if req.mode in SINGLE_MODES:  # comparison me 4 answers hote hain, isliye sirf final
            token_sink.set(lambda text: events.put({"type": "token", "content": text}))
        try:
            events.put({"type": "done", "data": handle_query(req)})
        except HTTPException as exc:
            events.put({"type": "error", "detail": exc.detail})
        except Exception as exc:
            events.put({"type": "error", "detail": f"{type(exc).__name__}: {exc}"})
    threading.Thread(target=copy_context().run, args=(worker,), daemon=True).start()

    def stream():
        while True:
            event = events.get()
            yield json.dumps(event, ensure_ascii=False) + "\n"
            if event["type"] != "token":
                return
    return StreamingResponse(stream(), media_type="application/x-ndjson")
