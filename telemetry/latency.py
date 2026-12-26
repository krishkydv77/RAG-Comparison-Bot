import time
from dataclasses import dataclass

from logger import pipeline_logger


@dataclass
class TelemetryMetrics:
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    tps: float = 0.0
    throughput_tokens_per_sec: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0


class LatencyTracker:
    """Ek call ka latency, TTFT, TPS aur throughput measure karta hai."""

    def __init__(self) -> None:
        self.start = time.perf_counter()
        self.end: float | None = None
        self.generation_start: float | None = None
        self.first_token: float | None = None

    def mark_generation_start(self) -> None:
        """Model ne pehla chunk bheja (reasoning ya answer)."""
        if self.generation_start is None:
            self.generation_start = time.perf_counter()

    def mark_first_token(self) -> None:
        """Pehla visible answer token."""
        if self.first_token is None:
            self.mark_generation_start()
            self.first_token = time.perf_counter()

    def stop(self) -> None:
        if self.end is None:
            self.end = time.perf_counter()

    @property
    def latency_ms(self) -> float:
        return ((self.end or time.perf_counter()) - self.start) * 1000.0

    @property
    def ttft_ms(self) -> float:
        if self.first_token is None:
            return self.latency_ms
        return (self.first_token - self.start) * 1000.0

    def compute_rates(self, input_tokens: int, output_tokens: int) -> tuple[float, float]:
        end = self.end or time.perf_counter()
        generation_sec = max(0.001, end - (self.generation_start or self.start))
        total_sec = max(0.001, end - self.start)
        return output_tokens / generation_sec, (input_tokens + output_tokens) / total_sec


class Timer:
    def __init__(self):
        self.start = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000.0
        return False


def log_step(
    file_name: str,
    function_name: str,
    step: str,
    latency_ms: float = 0.0,
    ttft_ms: float = 0.0,
    tps: float = 0.0,
    throughput: float = 0.0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float = 0.0,
    cost_inr: float = 0.0,
    extra: str = "",
    status: str = "OK",
):
    pipeline_logger.log_step(
        file_name=file_name,
        function_name=function_name,
        step=step,
        status=status,
        metrics=TelemetryMetrics(
            latency_ms=latency_ms, ttft_ms=ttft_ms, tps=tps,
            throughput_tokens_per_sec=throughput, input_tokens=input_tokens,
            output_tokens=output_tokens, total_tokens=input_tokens + output_tokens,
            cost_usd=cost_usd, cost_inr=cost_inr,
        ),
        notes=extra,
    )
