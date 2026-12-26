import os
from rag.vector_store import hybrid_retrieve, call_groq_stream
from telemetry.latency import log_step, Timer

def run_simple_rag(query: str, model: str | None = None) -> dict:
    model = model or os.getenv("GROQ_MODEL_FAST", "openai/gpt-oss-20b")
    with Timer() as total_t:
        chunks = hybrid_retrieve(query, top_k=4, use_hyde=False, use_reranker=True, model=model)
        context = "\n\n".join([f"[{c['source']}] {c['text']}" for c in chunks])
        prompt = f"Answer the question strictly using the context below.\n\nContext:\n{context}\n\nQuestion: {query}"
        res = call_groq_stream(prompt, model=model)

    log_step(
        "rag/rag.py", "run_simple_rag", "Completed Simple RAG",
        latency_ms=total_t.elapsed_ms,
    )
    return {
        "mode": "simple_rag",
        "answer": res["text"],
        "sources": list({c["source"] for c in chunks}),
        "model": res["model"],
        "latency_ms": round(total_t.elapsed_ms, 2),
        "ttft_ms": res["ttft_ms"],
        "tps": res["tps"],
        "throughput": res["throughput"],
        "input_tokens": res["input_tokens"],
        "output_tokens": res["output_tokens"],
        "cost_usd": res["cost_usd"],
        "cost_inr": res["cost_inr"],
    }