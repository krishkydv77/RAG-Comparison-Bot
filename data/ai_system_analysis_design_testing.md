# AI System Analysis, Design, and Testing

## 1. Requirements & Problem Framing
Production AI systems require explicit SLAs for p95 latency, Time to First Token (TTFT), grounding accuracy, token cost per request, and PII/safety boundaries.

## 2. Architecture Patterns
- **Retrieval-Augmented Generation (RAG)**: Combines semantic embeddings, lexical indexes (BM25), cross-encoder reranking, and query expansion (such as HyDE) to ground LLM generations.
- **Agentic & Tool Workflows**: Use Model Context Protocol (MCP) servers with strict schemas, timeouts, and deterministic fallbacks.
- **Telemetry & Observability**: Track per-stage latency, TTFT, tokens per second (TPS), throughput, and billing-aware cost.

## 3. Testing Strategy
- **Unit & Retrieval Tests**: Recall@k, MRR, nDCG, chunk boundary checks.
- **Generation & Grounding Tests**: Faithfulness, citation coverage, hallucination rate, prompt-injection resistance.
- **Load & Chaos Tests**: Concurrent streaming benchmarks, LLM provider failover, index corruption recovery.