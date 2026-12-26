import os
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

from logger import pipeline_logger
from rag.rag import run_simple_rag
from rag.agenticrag import run_agentic_rag
from rag.graphrag import run_graph_rag
from rag.vectorlessrag import run_vectorless_rag
from telemetry.latency import log_step, Timer

METRIC_KEYS = ["latency_ms", "ttft_ms", "tps", "throughput", "input_tokens", "output_tokens", "cost_usd", "cost_inr"]


def _run_safely(mode: str, runner, query: str, model: str | None) -> dict:
    """Ek RAG fail ho to baaki comparison chalta rahe."""
    with pipeline_logger.mode(mode), Timer() as t:
        try:
            result = runner(query, model=model)
            result["e2e_ttft_ms"] = pipeline_logger.e2e_ttft_ms()
            return result
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            log_step("rag/compersionrag.py", "_run_safely", "mode_failed", extra=error, status="ERROR")
    failed = {key: 0 for key in METRIC_KEYS}
    failed.update(mode=mode, model=model or "-", latency_ms=round(t.elapsed_ms, 2),
                  e2e_ttft_ms=0, answer=error, sources=[], status="error")
    return failed


def run_comparison_rag(query: str, model_fast: str | None = None, model_large: str | None = None) -> dict:
    with Timer() as total_t:
        jobs = [
            ("simple_rag", run_simple_rag, model_fast),
            ("agentic_rag", run_agentic_rag, model_fast),
            ("graph_rag", run_graph_rag, model_large),
            ("vectorless_rag", run_vectorless_rag, model_fast),
        ]
        if os.getenv("COMPARISON_PARALLEL", "true").lower() == "true":
            # saath-saath: total time = sabse slow mode, sum nahi
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                futures = [pool.submit(copy_context().run, _run_safely, mode, fn, query, model) for mode, fn, model in jobs]
                results = [f.result() for f in futures]
        else:
            results = [_run_safely(mode, fn, query, model) for mode, fn, model in jobs]

        # Lower latency + lower cost + richer answer score
        def score_fn(r):
            return (r["latency_ms"] * 0.4) + (r["cost_inr"] * 1000 * 0.4) - (min(len(r["answer"]), 1000) * 0.05)

        successful = [r for r in results if r.get("status") != "error"]
        best = min(successful, key=score_fn) if successful else None

        comparison_table = [
            {
                "mode": r["mode"],
                "model": r["model"],
                **{key: r[key] for key in METRIC_KEYS},
                "e2e_ttft_ms": r["e2e_ttft_ms"],
                "status": r.get("status", "ok"),
                "retrieval_mode": r.get("retrieval_mode"),
                "is_best": best is not None and r["mode"] == best["mode"],
            }
            for r in results
        ]

    for row in comparison_table:
        pipeline_logger.add_summary(row)

    log_step(
        "rag/compersionrag.py", "run_comparison_rag",
        f"Best RAG selected: {best['mode'] if best else 'none (all failed)'}",
        latency_ms=total_t.elapsed_ms,
        extra=f"total_cost_inr={sum(r['cost_inr'] for r in results):.4f}",
    )

    return {
        "mode": "comparison_rag",
        "best_mode": best["mode"] if best else None,
        "answer": best["answer"] if best else "\n".join(f"{r['mode']}: {r['answer']}" for r in results),
        "sources": best["sources"] if best else [],
        "comparison_table": comparison_table,
        "total_latency_ms": round(total_t.elapsed_ms, 2),
        "total_cost_inr": round(sum(r["cost_inr"] for r in results), 4),
    }
