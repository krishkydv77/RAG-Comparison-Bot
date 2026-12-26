import os
from rag.vector_store import hybrid_retrieve, call_groq_stream
from mcp.client import MCPClient
from telemetry.latency import log_step, Timer

mcp_client = MCPClient()

def run_agentic_rag(query: str, model: str | None = None) -> dict:
    model = model or os.getenv("GROQ_MODEL_FAST", "openai/gpt-oss-20b")
    with Timer() as total_t:
        # Step 1: MCP tool calls
        doc_info = mcp_client.call_tool("list_documents")
        words = [w.strip("?.,!:;\"'") for w in query.split()]
        kw = max(words, key=len, default="AI") or "AI"  # sabse lamba word = sabse kaam ka keyword
        kw_hits = mcp_client.call_tool("keyword_search", keyword=kw, max_hits=3)

        # Step 2: Hybrid retrieval with HyDE + Reranker
        hyde_calls: list = []
        chunks = hybrid_retrieve(query, top_k=4, use_hyde=True, use_reranker=True, model=model, usage_sink=hyde_calls)
        context = "\n\n".join([f"[{c['source']}] {c['text']}" for c in chunks])

        # Step 3: Agent synthesis
        prompt = (
            f"You are an Agentic RAG assistant.\n"
            f"Available files (MCP): {', '.join(f['name'] for f in doc_info['files'][:20])}\n"
            f"Keyword hits (MCP): {' | '.join(h['text'][:120] for h in kw_hits['hits'][:2]) or 'none'}\n\n"
            f"Retrieved Context:\n{context}\n\n"
            f"Question: {query}\n"
            f"Give a short, well-grounded answer."
        )
        res = call_groq_stream(prompt, model=model)

    # HyDE bhi ek paid LLM call hai, isliye total me jodo
    calls = [*hyde_calls, res]
    input_tokens = sum(c["input_tokens"] for c in calls)
    output_tokens = sum(c["output_tokens"] for c in calls)
    cost_usd = round(sum(c["cost_usd"] for c in calls), 6)
    cost_inr = round(sum(c["cost_inr"] for c in calls), 4)

    log_step(
        "rag/agenticrag.py", "run_agentic_rag", "Completed Agentic RAG",
        latency_ms=total_t.elapsed_ms,
    )
    return {
        "mode": "agentic_rag",
        "answer": res["text"],
        "sources": list({c["source"] for c in chunks}),
        "model": res["model"],
        "latency_ms": round(total_t.elapsed_ms, 2),
        "ttft_ms": res["ttft_ms"],
        "tps": res["tps"],
        "throughput": res["throughput"],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
        "cost_inr": cost_inr,
    }