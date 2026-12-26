
import csv
import io
import os
import re
from pathlib import Path

from pypdf import PdfReader

from telemetry.latency import log_step

DATA_DIR = "data"
SUPPORTED = {".pdf", ".docx", ".csv", ".xlsx", ".xlsm", ".xls", ".md", ".txt"}
TABLE_TYPES = {".csv", ".xlsx", ".xlsm", ".xls"}
_cache: dict[str, tuple[tuple[int, int], list[tuple[str, str]]]] = {}


def list_data_files() -> list[Path]:
    root = Path(DATA_DIR)
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith("."))


def _decode(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _table_sections(name: str, rows: list[list]) -> list[tuple[str, str]]:
    """Har row 'column: value' banti hai, taaki chunk akela bhi samajh aaye."""
    rows = [r for r in rows if any(str(c).strip() for c in r if c is not None)]
    if not rows:
        return []
    header = [str(c).strip() if c not in (None, "") else f"col{i + 1}" for i, c in enumerate(rows[0])]
    if len(rows) == 1:
        return [(f"{name} header", ", ".join(header))]
    sections, buf, start = [], "", 2
    for number, row in enumerate(rows[1:], 2):
        line = "; ".join(f"{h}: {c}" for h, c in zip(header, row) if c not in (None, ""))
        if buf and len(buf) + len(line) > 450:
            sections.append((f"{name} rows {start}-{number - 1}", buf))
            buf, start = "", number
        buf = f"{buf}\n{line}" if buf else line
    if buf:
        sections.append((f"{name} rows {start}-{len(rows)}", buf))
    return sections


def _text_sections(text: str) -> list[tuple[str, str]]:
    blocks = re.split(r"\n(?=#{1,6}\s)", text)
    return [(f"sec.{i}", b.strip()) for i, b in enumerate(blocks, 1) if b.strip()]


def _parse(path: Path) -> list[tuple[str, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = [(f"p.{i}", (p.extract_text() or "").strip()) for i, p in enumerate(PdfReader(str(path)).pages, 1)]
        return [(label, text) for label, text in pages if text]
    if suffix == ".docx":
        from docx import Document

        document = Document(str(path))
        blocks, current = [], []
        for para in document.paragraphs:
            if para.style is not None and para.style.name.startswith("Heading") and current:
                blocks.append("\n".join(current))
                current = []
            if para.text.strip():
                current.append(para.text.strip())
        if current:
            blocks.append("\n".join(current))
        sections = [(f"sec.{i}", b) for i, b in enumerate(blocks, 1)]
        for n, table in enumerate(document.tables, 1):
            sections += _table_sections(f"table{n}", [[c.text.strip() for c in r.cells] for r in table.rows])
        return sections
    if suffix == ".csv":
        text = _decode(path)
        try:
            dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        return _table_sections("csv", list(csv.reader(io.StringIO(text), dialect)))
    if suffix in {".xlsx", ".xlsm"}:
        from openpyxl import load_workbook

        book = load_workbook(str(path), read_only=True, data_only=True)
        sections = []
        for sheet in book.worksheets:
            sections += _table_sections(sheet.title, [list(r) for r in sheet.iter_rows(values_only=True)])
        book.close()
        return sections
    if suffix == ".xls":
        import xlrd

        book = xlrd.open_workbook(str(path))
        sections = []
        for sheet in book.sheets():
            sections += _table_sections(sheet.name, [sheet.row_values(i) for i in range(sheet.nrows)])
        return sections
    return _text_sections(_decode(path))


def read_sections(path: Path, parse_as: Path | None = None) -> list[tuple[str, str]]:
    stat = os.stat(path)
    signature = (stat.st_mtime_ns, stat.st_size)
    key = str(path)
    if key not in _cache or _cache[key][0] != signature:
        _cache[key] = (signature, _parse(path))
    return _cache[key][1]


def load_all() -> list[tuple[Path, list[tuple[str, str]]]]:
    """Saari files; jo padhi na ja sake wo WARN ke saath skip."""
    loaded = []
    for path in list_data_files():
        try:
            loaded.append((path, read_sections(path)))
        except Exception as exc:
            log_step("rag/loaders.py", "load_all", "file_skipped", extra=f"{path.name}: {type(exc).__name__}: {exc}", status="WARN")
    return loaded
