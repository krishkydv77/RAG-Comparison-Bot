"""
Central structured logger.

Har request (aur startup) ke end me ek report banti hai - terminal aur log/log.md dono me:
  1. Pipeline Steps          - kaunsa function chala, status, latency
  2. Cost & Latency (calls)  - har billable call (Groq LLM / PageIndex) ka breakdown
  3. Summary                 - har RAG mode ke final metrics (comparison jaisi table)
"""
from __future__ import annotations

import itertools
import os
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Iterator

LOG_DIR = "log"
LOG_FILE = os.path.join(LOG_DIR, "log.md")

_current_report: ContextVar["Report | None"] = ContextVar("current_report", default=None)
_current_mode: ContextVar[dict | None] = ContextVar("current_mode", default=None)


def _cell(value: Any, limit: int = 0) -> str:
    text = " ".join(str(value).split()).replace("|", "/")
    if limit and len(text) > limit:
        text = text[: limit - 3] + "..."
    return text


def _ascii_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def fmt(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    return "\n".join([line, fmt(headers), line, *(fmt(r) for r in rows), line])


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


class Report:
    def __init__(self, title: str, query: str = "") -> None:
        self.title = title
        self.query = query
        self.started = datetime.now()
        self.steps: list[dict[str, Any]] = []
        self.summary: list[dict[str, Any]] = []
        self.blocks: list[tuple[str, str]] = []  # e.g. vectorless tree


class PipelineLogger:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counter = itertools.count(1)

    # ---------- context ----------
    @contextmanager
    def request(self, title: str, query: str = "") -> Iterator[Report]:
        report = Report(f"#{next(self._counter)} | {title}", query)
        token = _current_report.set(report)
        try:
            yield report
        finally:
            _current_report.reset(token)
            self._flush(report)

    @contextmanager
    def mode(self, name: str) -> Iterator[None]:
        token = _current_mode.set({"name": name, "start": time.perf_counter(), "first": None})
        try:
            yield
        finally:
            _current_mode.reset(token)

    # ---------- end-to-end TTFT ----------
    def mark_first_answer_token(self) -> None:
        state = _current_mode.get()
        if state and state["first"] is None:
            state["first"] = time.perf_counter()

    def e2e_ttft_ms(self) -> float:
        """Mode shuru hone se pehle answer token tak (retrieval + HyDE + wait sab shamil)."""
        state = _current_mode.get()
        if not state or state["first"] is None:
            return 0.0
        return round((state["first"] - state["start"]) * 1000, 2)

    def add_block(self, heading: str, text: str) -> None:
        report = _current_report.get()
        if report is None:
            self._write(f"\n[{heading}]\n{text}", f"### {heading}\n\n```text\n{text}\n```\n")
        else:
            report.blocks.append((heading, text))

    # ---------- recording ----------
    def log_step(
        self,
        file_name: str,
        function_name: str,
        step: str,
        status: str = "OK",
        metrics: Any | None = None,
        notes: str = "",
        extra: Any | None = None,
    ) -> None:
        note = str(notes or "")
        if extra:
            note = f"{note} | {extra}" if note else str(extra)
        entry = {
            "mode": (_current_mode.get() or {}).get("name", "-"),
            "where": f"{file_name}::{function_name}",
            "step": step,
            "status": status,
            "metrics": metrics,
            "notes": note,
        }
        report = _current_report.get()
        if report is None:
            latency = getattr(metrics, "latency_ms", 0.0)
            ts = datetime.now().strftime("%H:%M:%S")
            line = f"[{ts}] {status:<5} {entry['where']} | {step} | {latency:.2f} ms | {_cell(note)}"
            self._write(line, f"- `{ts}` **{status}** `{entry['where']}` | {step} | {latency:.2f} ms | {_cell(note)}\n")
            return
        report.steps.append(entry)
        if status == "ERROR":  # errors turant terminal par bhi dikhao
            self._print(f"!! ERROR {entry['where']} | {step} | {_cell(note)}")

    def add_summary(self, result: dict[str, Any]) -> None:
        report = _current_report.get()
        if report is not None:
            report.summary.append(result)

    # ---------- rendering ----------
    def _tables(self, report: Report) -> list[tuple[str, list[str], list[list[str]], list[list[str]]]]:
        """(heading, headers, terminal_rows, markdown_rows)"""
        tables = []

        if report.steps:
            headers = ["#", "Mode", "File::Function", "Step", "Status", "Latency (ms)", "TTFT (ms)", "Notes"]

            def step_rows(limit: int) -> list[list[str]]:
                return [
                    [
                        str(i),
                        e["mode"],
                        _cell(e["where"]),
                        _cell(e["step"]),
                        e["status"],
                        f"{getattr(e['metrics'], 'latency_ms', 0.0):.2f}",
                        f"{e['metrics'].ttft_ms:.2f}" if getattr(e["metrics"], "ttft_ms", 0) else "-",
                        _cell(e["notes"], limit) or "-",
                    ]
                    for i, e in enumerate(sorted(report.steps, key=lambda x: x["mode"]), 1)
                ]

            tables.append(("Pipeline Steps", headers, step_rows(60), step_rows(0)))

        calls = [
            e for e in report.steps
            if e["metrics"] is not None and (e["metrics"].total_tokens or e["metrics"].cost_usd)
        ]
        if calls:
            headers = [
                "Mode", "Call", "Latency (ms)", "TTFT (ms)", "TPS", "Throughput (tok/s)",
                "Tokens (In/Out)", "Cost ($)", "Cost (INR)",
            ]
            rows = []
            for e in calls:
                m = e["metrics"]
                rows.append([
                    e["mode"], _cell(e["step"]), f"{m.latency_ms:.2f}", f"{m.ttft_ms:.2f}",
                    f"{m.tps:.2f}", f"{m.throughput_tokens_per_sec:.2f}",
                    f"{m.input_tokens} / {m.output_tokens}", f"{m.cost_usd:.6f}", f"{m.cost_inr:.4f}",
                ])
            tables.append(("Cost & Latency (per call)", headers, rows, rows))

        if report.summary:
            headers = [
                "RAG Mode", "Model", "Latency (ms)", "TTFT (ms)", "E2E TTFT (ms)", "TPS", "Throughput (tok/s)",
                "Tokens (In/Out)", "Cost ($)", "Cost (INR)", "Status",
            ]
            rows = []
            for r in report.summary:
                if r.get("status") == "error":
                    status = "FAILED"
                else:
                    status = "BEST" if r.get("is_best") else "OK"
                if r.get("retrieval_mode"):
                    status += f" ({r['retrieval_mode']})"
                rows.append([
                    r["mode"], str(r.get("model", "-")),
                    f"{r.get('latency_ms', 0):.2f}", f"{r.get('ttft_ms', 0):.2f}", f"{r.get('e2e_ttft_ms', 0):.2f}",
                    f"{r.get('tps', 0):.2f}", f"{r.get('throughput', 0):.2f}",
                    f"{r.get('input_tokens', 0)} / {r.get('output_tokens', 0)}",
                    f"{r.get('cost_usd', 0):.6f}", f"{r.get('cost_inr', 0):.4f}", status,
                ])
            tables.append(("Summary", headers, rows, rows))
        return tables

    def _flush(self, report: Report) -> None:
        ts = report.started.strftime("%Y-%m-%d %H:%M:%S")
        term = ["", "=" * 100, f"{report.title} | {ts}"]
        md = [f"## {report.title.replace('|', '-')} - {ts}", ""]
        if report.query:
            term.append(f"Query: {_cell(report.query, 200)}")
            md += [f"**Query:** {_cell(report.query)}", ""]
        for heading, headers, term_rows, md_rows in self._tables(report):
            term += ["", f"[{heading}]", _ascii_table(headers, term_rows)]
            md += [f"### {heading}", "", _md_table(headers, md_rows), ""]
        for heading, text in report.blocks:
            term += ["", f"[{heading}]", text]
            md += [f"### {heading}", "", "```text", text, "```", ""]
        term.append("=" * 100)
        self._write("\n".join(term), "\n".join(md) + "\n")

    @staticmethod
    def _print(text: str) -> None:
        try:
            print(text, flush=True)
        except UnicodeEncodeError:  # purana Windows console
            print(text.encode("ascii", "replace").decode(), flush=True)

    def _write(self, terminal_text: str, markdown_text: str) -> None:
        with self._lock:
            self._print(terminal_text)
            try:
                os.makedirs(LOG_DIR, exist_ok=True)
                new_file = not os.path.exists(LOG_FILE)
                with open(LOG_FILE, "a", encoding="utf-8") as f:
                    if new_file:
                        f.write("# RAG Comparison Bot - Execution & Telemetry Log\n\n")
                    f.write(markdown_text + "\n")
            except OSError as exc:
                self._print(f"log file write failed: {exc}")


pipeline_logger = PipelineLogger()
