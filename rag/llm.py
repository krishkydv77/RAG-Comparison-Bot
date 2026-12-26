
import os
import threading
import time
from contextvars import ContextVar
from typing import Callable

import groq
from dotenv import load_dotenv

from logger import pipeline_logger
from telemetry.cost import calculate_cost
from telemetry.latency import log_step, LatencyTracker

load_dotenv()

REASONING_EFFORT = os.getenv("REASONING_EFFORT", "low").strip()      # low | medium | high
MAX_ANSWER_TOKENS = int(os.getenv("MAX_ANSWER_TOKENS", "700"))       # reasoning tokens bhi isi me
MAX_RATE_LIMIT_WAIT = float(os.getenv("MAX_RATE_LIMIT_WAIT", "60"))  # seconds

ANSWER_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer only from the given context, directly and concisely: "
    "at most about 150 words unless the user asks for detail."
)

# streaming endpoint yahan callback set karta hai
token_sink: ContextVar[Callable[[str], None] | None] = ContextVar("token_sink", default=None)

_client = None
_client_lock = threading.Lock()


def get_client() -> groq.Groq:
    global _client
    with _client_lock:
        if _client is None:
            # retries khud karte hain taaki rate-limit ka intezaar log me dikhe
            _client = groq.Groq(api_key=os.getenv("GROQ_API_KEY"), max_retries=0)
    return _client


def _open_stream(params: dict):
    """Stream kholta hai. (stream, tracker) return karta hai."""
    for attempt in range(4):
        tracker = LatencyTracker()
        try:
            return get_client().chat.completions.create(**params), tracker
        except groq.RateLimitError as exc:
            try:
                wait = float(exc.response.headers.get("retry-after", 2))
            except ValueError:
                wait = 2.0
            if attempt == 3 or wait > MAX_RATE_LIMIT_WAIT:
                raise
            log_step(
                "rag/llm.py", "_open_stream", "rate_limit_wait", latency_ms=wait * 1000,
                extra=f"Groq 429: {params['model']} ki limit poori, {wait:g}s ruk rahe hain", status="WARN",
            )
            time.sleep(wait)
        except (groq.APIConnectionError, groq.InternalServerError) as exc:
            if attempt >= 2:
                raise
            log_step("rag/llm.py", "_open_stream", "retry", extra=type(exc).__name__, status="WARN")
            time.sleep(0.5)


def call_groq_stream(
    prompt: str,
    model: str,
    system_prompt: str = ANSWER_SYSTEM_PROMPT,
    stage: str = "llm_generation",
    max_tokens: int | None = None,
    is_answer: bool = True,
) -> dict:
    """Streams from Groq to measure real TTFT, TPS, throughput, tokens, and cost."""
    params = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "temperature": 0.2,
        "max_completion_tokens": max_tokens or MAX_ANSWER_TOKENS,
    }
    if "gpt-oss" in model:
        params["reasoning_effort"] = REASONING_EFFORT

    stream, tracker = _open_stream(params)
    sink = token_sink.get() if is_answer else None
    parts: list[str] = []
    usage = None
    finish_reason = None

    for chunk in stream:
        x_groq = getattr(chunk, "x_groq", None)
        if x_groq is not None and getattr(x_groq, "usage", None):
            usage = x_groq.usage
        if not chunk.choices:
            continue
        finish_reason = chunk.choices[0].finish_reason or finish_reason
        delta = chunk.choices[0].delta
        if getattr(delta, "reasoning", None):
            tracker.mark_generation_start()
        if delta.content:
            tracker.mark_first_token()
            if is_answer:
                pipeline_logger.mark_first_answer_token()
            parts.append(delta.content)
            if sink:
                sink(delta.content)

    tracker.stop()
    text = "".join(parts).strip()

    # Groq ke actual tokens; na mile to ~4 chars per token estimate
    if usage is not None:
        in_tokens, out_tokens = usage.prompt_tokens, usage.completion_tokens
    else:
        in_tokens = max(1, (len(system_prompt) + len(prompt)) // 4)
        out_tokens = max(1, len(text) // 4)
    tps, throughput = tracker.compute_rates(in_tokens, out_tokens)

    res = {
        "text": text,
        "latency_ms": round(tracker.latency_ms, 2),
        "ttft_ms": round(tracker.ttft_ms, 2),
        "tps": round(tps, 2),
        "throughput": round(throughput, 2),
        **calculate_cost(model, in_tokens, out_tokens),
    }
    truncated = finish_reason == "length"
    log_step(
        "rag/llm.py", "call_groq_stream", stage,
        latency_ms=res["latency_ms"], ttft_ms=res["ttft_ms"], tps=res["tps"],
        throughput=res["throughput"], input_tokens=in_tokens, output_tokens=out_tokens,
        cost_usd=res["cost_usd"], cost_inr=res["cost_inr"],
        extra=f"model={model}, tokens={'actual' if usage is not None else 'estimated'}"
        + (", TRUNCATED (MAX_ANSWER_TOKENS badhayein)" if truncated else ""),
        status="WARN" if truncated else "OK",
    )
    if is_answer and not text:
        raise RuntimeError("Model ne khaali answer diya. .env me MAX_ANSWER_TOKENS badhayein.")
    return res
