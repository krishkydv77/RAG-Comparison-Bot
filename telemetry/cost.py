import os
from dotenv import load_dotenv

load_dotenv()

USD_TO_INR = float(os.getenv("USD_TO_INR", "85.0"))

# Groq price per 1M tokens (USD), December 2026. Rate badle to yahin update karein:
# https://console.groq.com/docs/models
MODEL_PRICING = {
    "openai/gpt-oss-20b": {"input": 0.17, "output": 0.36},
    "openai/gpt-oss-120b": {"input": 0.33, "output": 0.71},
}
DEFAULT_PRICING = {"input": 0.17, "output": 0.36}

# PageIndex Page Search: 1 credit = $0.01 ($0.10 per 1000 pages)
PAGEINDEX_USD_PER_CREDIT = float(os.getenv("PAGEINDEX_USD_PER_CREDIT", "0.01"))


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> dict:
    pricing = MODEL_PRICING.get(model, DEFAULT_PRICING)
    input_cost_usd = (input_tokens / 1_000_000) * pricing["input"]
    output_cost_usd = (output_tokens / 1_000_000) * pricing["output"]
    total_usd = input_cost_usd + output_cost_usd
    total_inr = total_usd * USD_TO_INR
    return {
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": round(total_usd, 6),
        "cost_inr": round(total_inr, 4),
    }


class CostCalculator:
    """(cost_usd, cost_inr) return karta hai."""

    def calculate(self, input_tokens: int, output_tokens: int, model: str) -> tuple[float, float]:
        info = calculate_cost(model, input_tokens, output_tokens)
        return info["cost_usd"], info["cost_inr"]

    def pageindex(self, credits: float) -> tuple[float, float]:
        usd = credits * PAGEINDEX_USD_PER_CREDIT
        return round(usd, 6), round(usd * USD_TO_INR, 4)
