
from __future__ import annotations

import math
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from logger import pipeline_logger
from rag.llm import call_groq_stream
from rag.loaders import load_all
from telemetry.cost import CostCalculator
from telemetry.latency import TelemetryMetrics, Timer, log_step

try:
    from pageindex import PageSearchClient  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    PageSearchClient = None  # type: ignore[assignment]

FILE_NAME = "rag/vectorlessrag.py"
TOP_K = int(os.getenv("VECTORLESS_TOP_K", "3"))
PAGE_CHARS = int(os.getenv("VECTORLESS_PAGE_CHARS", "1200"))
STOPWORDS = set(
    "a an the is are was were be to of in on for and or with what which who how why when where does do "
    "this that it me about tell explain kya hai hain ka ki ke ko se mein me aur batao".split()
)
HEADING = re.compile(r"^\s*(#{1,6}\s+.+|\d+(\.\d+)*\.?\s+[A-Z].{2,70})$")


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


def _best_window(text: str, query: str, limit: int) -> str:
    """Page ka query se sabse zyada milta hissa (kam tokens = kam cost aur TTFT)."""
    if len(text) <= limit:
        return text
    terms = set(_words(query))
    step = max(1, limit // 4)
    starts = range(0, len(text) - limit + step, step)
    best = max(starts, key=lambda s: len(terms & set(_words(text[s:s + limit]))))
    return text[best:best + limit]


@dataclass
class TreeNode:
    doc_name: str
    page_hint: str
    title: str
    content: str
    headings: list[str] = field(default_factory=list)


def _make_node(doc_name: str, label: str, text: str) -> TreeNode:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    headings = [ln.lstrip("# ").strip() for ln in lines if HEADING.match(ln)]
    title = headings[0] if headings else (lines[0] if lines else label)
    return TreeNode(doc_name, label, title[:70], text, headings[1:5])


class VectorlessRAGService:
    def __init__(self) -> None:
        self.api_key = os.getenv("PAGEINDEX_API_KEY", "").strip()
        self.retrieval = os.getenv("VECTORLESS_RETRIEVAL", "pageindex").strip().lower()
        self.use_cache = os.getenv("PAGEINDEX_CACHE", "true").strip().lower() == "true"
        self.cost_calc = CostCalculator()
        self.nodes: list[TreeNode] = []
        self.doc_ids: dict[str, str] = {}
        self._uploaded: dict[str, tuple[tuple[int, int], str]] = {}
        self._search_cache: dict[tuple, dict] = {}
        self._lock = threading.Lock()
        self.built = False
        self.client = None
        if self.retrieval == "pageindex":
            if not self.api_key:
                self._warn("pageindex_init", "PAGEINDEX_API_KEY not configured; local tree search use hoga")
            elif PageSearchClient is None:
                self._warn("pageindex_init", "pageindex SDK missing; run: pip install -r requirements.txt")
            else:
                self.client = PageSearchClient(api_key=self.api_key)

    @staticmethod
    def _warn(step: str, note: str) -> None:
        log_step(FILE_NAME, "VectorlessRAGService", step, extra=note, status="WARN")

    # ---------- indexing ----------
    def _upload(self, path: Path) -> str | None:
        stat = path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        cached = self._uploaded.get(path.name)
        if cached and cached[0] == signature:
            return cached[1]
        with Timer() as t:
            try:
                # upload() sirf pages store karta hai; same file dobara = wahi document
                doc_id = str(self.client.upload(str(path), timeout=180)["doc_id"])
            except Exception as exc:
                self._warn("pageindex_upload", f"{path.name}: {type(exc).__name__}: {exc}")
                return None
        self._uploaded[path.name] = (signature, doc_id)
        log_step(FILE_NAME, "_upload", "pageindex_upload", latency_ms=t.elapsed_ms, extra=f"{path.name} -> {doc_id}")
        return doc_id

    def build_index(self) -> None:
        with self._lock, Timer() as t:
            nodes: list[TreeNode] = []
            doc_ids: dict[str, str] = {}
            for path, sections in load_all():
                nodes += [_make_node(path.name, label, text) for label, text in sections]
                if self.client is not None and path.suffix.lower() == ".pdf":
                    doc_id = self._upload(path)
                    if doc_id:
                        doc_ids[path.name] = doc_id
            self.nodes, self.doc_ids = nodes, doc_ids
            self._search_cache.clear()
            self.built = True
        log_step(FILE_NAME, "build_index", "vectorless_tree_built", latency_ms=t.elapsed_ms,
                 extra=f"nodes={len(nodes)}, pageindex_docs={len(doc_ids)}")
        pipeline_logger.add_block("Vectorless RAG Tree (index)", self.tree_text())

    # ---------- tree view ----------
    def tree_text(self, selected: dict[tuple[str, str], float] | None = None, max_nodes: int = 25) -> str:
        selected = selected or {}
        lines = ["data/"]
        for doc in dict.fromkeys(n.doc_name for n in self.nodes):
            source = f"PageIndex {self.doc_ids[doc]}" if doc in self.doc_ids else "local"
            lines.append(f"+-- {doc}  [{source}]")
            doc_nodes = [n for n in self.nodes if n.doc_name == doc]
            shown = [n for i, n in enumerate(doc_nodes) if i < max_nodes or (doc, n.page_hint) in selected]
            for node in shown:
                key = (doc, node.page_hint)
                mark = f"   <== SELECTED (score {selected[key]:.2f})" if key in selected else ""
                lines.append(f"|   +-- {node.page_hint}: {node.title}{mark}")
                lines += [f"|   |     - {h[:70]}" for h in node.headings]
            if len(shown) < len(doc_nodes):
                lines.append(f"|   +-- ... {len(doc_nodes) - len(shown)} more nodes")
        return "\n".join(lines) if self.nodes else "data/  (empty)"

    # ---------- retrieval ----------
    def _search_one(self, query: str, doc_name: str, doc_id: str, top_k: int) -> tuple[str, dict | None, float, str]:
        key = (query, doc_id, top_k)
        if self.use_cache and key in self._search_cache:
            return doc_name, self._search_cache[key], 0.0, "cached"
        try:
            res = self.client.search(query, doc_id=doc_id, top_k=top_k, include_text=True)
        except Exception as exc:
            return doc_name, None, 0.0, f"{type(exc).__name__}: {exc}"
        if len(self._search_cache) >= 100:
            self._search_cache.clear()
        self._search_cache[key] = res
        return doc_name, res, float((res.get("usage") or {}).get("credits") or 0.0), ""

    def _pageindex_pages(self, query: str, top_k: int):
        """([(score, node)], search hue docs, credits)."""
        docs = dict(self.doc_ids)
        if not docs:
            return [], set(), 0.0
        with Timer() as t, ThreadPoolExecutor(max_workers=min(4, len(docs))) as pool:
            responses = list(pool.map(lambda d: self._search_one(query, d[0], d[1], top_k), docs.items()))
        found, covered, credits, notes = [], set(), 0.0, []
        local = {(n.doc_name, n.page_hint): n for n in self.nodes}
        for doc_name, res, used, note in responses:
            credits += used
            if note:
                notes.append(f"{doc_name}: {note}")
            if res is None:
                continue
            count = len(found)
            for entry in res.get("results") or []:
                for doc in entry.get("documents") or []:
                    for page in doc.get("pages") or doc.get("more_pages") or []:
                        if page.get("page") is None:
                            continue
                        hint = f"p.{int(page['page'])}"
                        known = local.get((doc_name, hint))
                        text = str(page.get("text") or "").strip() or (known.content if known else "")
                        if text:
                            title = known.title if known else hint
                            found.append((float(page.get("relevance") or 0.0), TreeNode(doc_name, hint, title, text)))
            if len(found) > count:
                covered.add(doc_name)
        found.sort(key=lambda item: item[0], reverse=True)
        cost_usd, cost_inr = self.cost_calc.pageindex(credits)
        failed = any(res is None for _, res, _, _ in responses) or not found
        pipeline_logger.log_step(
            FILE_NAME, "_pageindex_pages", "pageindex_page_search", status="WARN" if failed else "OK",
            metrics=TelemetryMetrics(latency_ms=t.elapsed_ms, cost_usd=cost_usd, cost_inr=cost_inr),
            notes=f"{len(found)} pages, credits={credits:g}" + (f" | {'; '.join(notes)}" if notes else ""),
        )
        return found, covered, credits

    def _local_pages(self, query: str, nodes: list[TreeNode]) -> list[tuple[float, TreeNode]]:
        terms = set(_words(query))
        bags = [set(_words(f"{n.title} {n.content}")) for n in nodes]
        df = {t: sum(t in b for b in bags) for t in terms}
        scored = [(sum(math.log(1 + len(nodes) / df[t]) for t in terms & bag), n) for bag, n in zip(bags, nodes)]
        return sorted((s for s in scored if s[0] > 0), key=lambda item: item[0], reverse=True)

    def retrieve(self, query: str, top_k: int = TOP_K):
        """([(score, node)], pageindex_credits, retrieval_mode)"""
        if not self.built:
            self.build_index()
        wants_pageindex = self.retrieval == "pageindex"
        found, covered, credits = self._pageindex_pages(query, top_k) if wants_pageindex else ([], set(), 0.0)
        with Timer() as t:
            local = self._local_pages(query, [n for n in self.nodes if n.doc_name not in covered])
            if found:
                if local:
                    found = [f for f in found if f[0] >= 0.2] or found[:1]
                selected = found[:top_k] + local[:2]
                mode = "pageindex+local" if local else "pageindex_sdk"
            else:
                selected = local[:top_k] or [(0.0, n) for n in self.nodes[:top_k]]
                mode = "local_fallback" if wants_pageindex else "local"
        log_step(FILE_NAME, "retrieve", "vectorless_select_pages", latency_ms=t.elapsed_ms,
                 extra=f"mode={mode}, pages=" + ", ".join(f"{n.doc_name}({n.page_hint})" for _, n in selected))
        pipeline_logger.add_block(
            f"Vectorless RAG Tree (query: {query[:60]})",
            self.tree_text({(n.doc_name, n.page_hint): s for s, n in selected}),
        )
        return selected, credits, mode


_service: VectorlessRAGService | None = None
_service_lock = threading.Lock()


def get_service() -> VectorlessRAGService:
    global _service
    with _service_lock:
        if _service is None:
            _service = VectorlessRAGService()
    return _service


def run_vectorless_rag(query: str, model: str | None = None) -> dict:
    """Baaki RAG modes jaisa result dict."""
    model = model or os.getenv("GROQ_MODEL_FAST", "openai/gpt-oss-20b")
    service = get_service()
    with Timer() as total_t:
        selected, credits, retrieval_mode = service.retrieve(query)
        context = "\n\n".join(
            f"[{n.doc_name} {n.page_hint}] {_best_window(n.content, query, PAGE_CHARS)}" for _, n in selected
        ) or "No documents available."
        res = call_groq_stream(f"Context:\n{context}\n\nQuestion: {query}", model=model)
    log_step(FILE_NAME, "run_vectorless_rag", "Completed Vectorless RAG", latency_ms=total_t.elapsed_ms)
    search_usd, search_inr = service.cost_calc.pageindex(credits)
    return {
        "mode": "vectorless_rag",
        "answer": res["text"],
        "sources": [f"{n.doc_name} ({n.page_hint})" for _, n in selected],
        "model": model,
        "retrieval_mode": retrieval_mode,
        "latency_ms": round(total_t.elapsed_ms, 2),
        "ttft_ms": res["ttft_ms"],
        "tps": res["tps"],
        "throughput": res["throughput"],
        "input_tokens": res["input_tokens"],
        "output_tokens": res["output_tokens"],
        # total cost = Groq LLM + PageIndex page search
        "cost_usd": round(res["cost_usd"] + search_usd, 6),
        "cost_inr": round(res["cost_inr"] + search_inr, 4),
    }



"""Vectorless RAG: document tree + PageIndex Page Search (no embeddings) + Groq streaming.

PageIndex sirf PDF leta hai, isliye baaki files (docx/excel/csv/md/txt) local tree se search hoti hain.
.env settings:
  VECTORLESS_RETRIEVAL=pageindex | local   (local = free aur kuch ms, par kam smart)
  PAGEINDEX_CACHE=true                     (same query dobara = koi naya charge nahi)
"""