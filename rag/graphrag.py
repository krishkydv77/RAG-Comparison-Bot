import os
import re
import networkx as nx
from rag.vector_store import hybrid_retrieve, call_groq_stream
from telemetry.latency import log_step, Timer

def _build_local_graph(chunks: list[dict]) -> nx.Graph:
    g = nx.Graph()
    for c in chunks:
        src = c["source"]
        terms = set(re.findall(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b", c["text"]))
        g.add_node(src, kind="document")
        for term in list(terms)[:12]:
            g.add_node(term, kind="entity")
            g.add_edge(src, term, relation="MENTIONS")
    return g

def run_graph_rag(query: str, model: str | None = None) -> dict:
    model = model or os.getenv("GROQ_MODEL_FAST", "openai/gpt-oss-20b")
    with Timer() as total_t:
        chunks = hybrid_retrieve(query, top_k=4, use_hyde=False, use_reranker=True, model=model)
        g = _build_local_graph(chunks)
        relations = [f"{u} --({d.get('relation','REL')})--> {v}" for u, v, d in list(g.edges(data=True))[:12]]
        graph_context = "\n".join(relations)
        text_context = "\n\n".join([f"[{c['source']}] {c['text']}" for c in chunks])

        prompt = (
            f"Use both the Knowledge Graph relations and document context to answer.\n\n"
            f"Graph Relations:\n{graph_context}\n\n"
            f"Document Context:\n{text_context}\n\n"
            f"Question: {query}"
        )
        res = call_groq_stream(prompt, model=model)

    log_step(
        "rag/graphrag.py", "run_graph_rag", "Completed GraphRAG",
        latency_ms=total_t.elapsed_ms,
        extra=f"nodes={g.number_of_nodes()}, edges={g.number_of_edges()}"
    )
    return {
        "mode": "graph_rag",
        "answer": res["text"],
        "sources": list({c["source"] for c in chunks}),
        "graph_nodes": g.number_of_nodes(),
        "graph_edges": g.number_of_edges(),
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