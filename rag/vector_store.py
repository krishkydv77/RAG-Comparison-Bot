import os
import threading

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from rag.llm import call_groq_stream  # noqa: F401  (baaki modules yahin se import karte hain)
from rag.loaders import load_all, TABLE_TYPES
from telemetry.latency import log_step, Timer

HYDE_MODEL = os.getenv("HYDE_MODEL", "openai/gpt-oss-20b")
RERANK_POOL = int(os.getenv("RERANK_POOL", "8"))

# Lazy-loaded singletons
_embedder = None
_reranker = None
_index = None  # (chunks, bm25, faiss_index) - ek saath badalta hai
_vectors: dict = {}  # chunk text -> embedding, reindex tez karne ke liye
_build_lock = threading.Lock()
_model_lock = threading.RLock()  # parallel comparison me local models ek-ek karke


def get_embedder():
    global _embedder
    with _model_lock:
        if _embedder is None:
            with Timer() as t:
                _embedder = SentenceTransformer("all-MiniLM-L6-v2")
            log_step("rag/vector_store.py", "get_embedder", "Loaded SentenceTransformer all-MiniLM-L6-v2", latency_ms=t.elapsed_ms)
    return _embedder


def get_reranker():
    global _reranker
    with _model_lock:
        if _reranker is None:
            with Timer() as t:
                _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            log_step("rag/vector_store.py", "get_reranker", "Loaded CrossEncoder reranker", latency_ms=t.elapsed_ms)
    return _reranker


def load_documents() -> list[dict]:
    docs = []
    for path, sections in load_all():
        if path.suffix.lower() in TABLE_TYPES:
            docs += [{"source": path.name, "text": text} for _, text in sections]
        else:
            docs.append({"source": path.name, "text": "\n".join(text for _, text in sections)})
    return docs


def chunk_text(text: str, source: str, chunk_size: int = 500, overlap: int = 80) -> list[dict]:
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append({"source": source, "text": chunk})
        start += chunk_size - overlap
    return chunks


def build_index():
    global _index
    with _build_lock, Timer() as t:
        chunks = []
        for d in load_documents():
            chunks.extend(chunk_text(d["text"], d["source"]))
        for i, chunk in enumerate(chunks):
            chunk["id"] = f"{chunk['source']}_{i}"

        if not chunks:
            _index = ([], None, None)
            log_step("rag/vector_store.py", "build_index", "No chunks found in data/", status="WARN")
            return

        texts = [c["text"] for c in chunks]
        new_texts = list({x for x in texts if x not in _vectors})
        if new_texts:
            with _model_lock:
                encoded = get_embedder().encode(new_texts, show_progress_bar=False).astype("float32")
            faiss.normalize_L2(encoded)
            _vectors.update(zip(new_texts, encoded))
        embeddings = np.array([_vectors[x] for x in texts], dtype="float32")
        for old in set(_vectors) - set(texts):
            del _vectors[old]

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        _index = (chunks, BM25Okapi([x.lower().split() for x in texts]), index)

    log_step("rag/vector_store.py", "build_index", "Built FAISS + BM25 index", latency_ms=t.elapsed_ms,
             extra=f"chunks={len(chunks)}, newly_embedded={len(new_texts)}")


def ensure_index():
    if _index is None:
        build_index()


def generate_hyde(query: str, model: str | None = None, usage_sink: list | None = None) -> str:
    """Chhota hypothetical paragraph; hamesha saste/tez HYDE_MODEL par."""
    res = call_groq_stream(
        prompt=f"Write 2 short factual sentences answering this question:\n{query}",
        model=HYDE_MODEL,
        system_prompt="Generate a concise hypothetical document snippet for retrieval.",
        stage="hyde_generation",
        max_tokens=300,
        is_answer=False,
    )
    if usage_sink is not None:
        usage_sink.append(res)
    return res["text"] or query


def hybrid_retrieve(query: str, top_k: int = 4, use_hyde: bool = False, use_reranker: bool = True, model: str = "openai/gpt-oss-20b", usage_sink: list | None = None) -> list[dict]:
    """FAISS + BM25 -> RRF (Reciprocal Rank Fusion) -> Optional CrossEncoder Reranker."""
    ensure_index()
    _chunks, _bm25, _faiss_index = _index
    if not _chunks:
        return []

    search_query = generate_hyde(query, model, usage_sink) if use_hyde else query

    with Timer() as t:
        embedder = get_embedder()
        with _model_lock:
            q_emb = embedder.encode([search_query], show_progress_bar=False).astype("float32")
        faiss.normalize_L2(q_emb)

        pool_k = min(max(RERANK_POOL, top_k), len(_chunks))
        _, dense_idx = _faiss_index.search(q_emb, pool_k)
        dense_ranks = {int(idx): rank + 1 for rank, idx in enumerate(dense_idx[0]) if idx != -1}

        bm25_scores = _bm25.get_scores(query.lower().split())
        sparse_order = np.argsort(bm25_scores)[::-1][:pool_k]
        sparse_ranks = {int(idx): rank + 1 for rank, idx in enumerate(sparse_order)}

        # Reciprocal Rank Fusion (RRF)
        rrf_k = 60
        candidate_ids = set(dense_ranks.keys()) | set(sparse_ranks.keys())
        rrf_scores = {}
        for cid in candidate_ids:
            score = 0.0
            if cid in dense_ranks:
                score += 1.0 / (rrf_k + dense_ranks[cid])
            if cid in sparse_ranks:
                score += 1.0 / (rrf_k + sparse_ranks[cid])
            rrf_scores[cid] = score

        ranked_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:pool_k]
        candidates = [_chunks[i] for i in ranked_ids]

        if use_reranker and candidates:
            reranker = get_reranker()
            pairs = [[query, c["text"]] for c in candidates]
            with _model_lock:
                scores = reranker.predict(pairs)
            scored = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)
            final_chunks = [item[0] for item in scored[:top_k]]
        else:
            final_chunks = candidates[:top_k]

    log_step(
        "rag/vector_store.py", "hybrid_retrieve",
        f"Hybrid RRF retrieval (hyde={use_hyde}, reranker={use_reranker})",
        latency_ms=t.elapsed_ms, extra=f"returned={len(final_chunks)}"
    )
    return final_chunks