"""UI ke Upload / Delete buttons ke endpoints (data/ folder)."""
import os
import re
import threading
from pathlib import Path
from urllib.parse import urlparse

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from logger import pipeline_logger
from rag.loaders import DATA_DIR, SUPPORTED, list_data_files, read_sections
from rag.vector_store import build_index
from rag.vectorlessrag import get_service
from telemetry.latency import log_step

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
router = APIRouter(prefix="/api/files")
_lock = threading.Lock()


def _check_origin(request: Request) -> None:
    """Koi doosri website aapke localhost par file upload/delete na kar sake."""
    origin = request.headers.get("origin")
    if origin and urlparse(origin).netloc != request.headers.get("host"):
        raise HTTPException(403, "Cross-origin request blocked")


def _safe_name(name: str) -> str:
    name = Path((name or "").replace("\\", "/")).name
    name = re.sub(r'[<>:"|?*\x00-\x1f]', "_", name).strip(" .")
    if not name:
        raise HTTPException(400, "Invalid file name")
    return name


def reindex() -> None:
    build_index()
    with pipeline_logger.mode("vectorless_rag"):
        get_service().build_index()


@router.get("")
def list_files():
    return {"files": [{"name": p.name, "size": p.stat().st_size} for p in list_data_files()]}


@router.post("")
def upload(request: Request, file: UploadFile = File(...), overwrite: bool = False):
    _check_origin(request)
    name = _safe_name(file.filename)
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(400, f"'{suffix or name}' supported nahi hai. Allowed: {', '.join(sorted(SUPPORTED))}"
                                 + (" (.doc ko .docx me save karein)" if suffix == ".doc" else ""))
    content = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File {MAX_UPLOAD_MB} MB se badi hai")

    with _lock, pipeline_logger.request(f"UPLOAD {name}"):
        os.makedirs(DATA_DIR, exist_ok=True)
        target = Path(DATA_DIR) / name
        if target.exists() and not overwrite:
            raise HTTPException(409, f"{name} pehle se maujood hai")
        temp = Path(DATA_DIR) / f".uploading{suffix}"
        try:
            temp.write_bytes(content)
            try:
                sections = read_sections(temp)
            except Exception as exc:
                raise HTTPException(400, f"File padhi nahi ja saki: {type(exc).__name__}: {exc}")
            if not sections:
                raise HTTPException(400, "File me koi text nahi mila (scanned/image PDF supported nahi)")
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
        log_step("files.py", "upload", "file_saved", extra=f"{name}, {len(content)} bytes")
        reindex()
    return {"saved": name}


@router.delete("/{name}")
def delete(name: str, request: Request):
    _check_origin(request)
    with _lock, pipeline_logger.request(f"DELETE {name}"):
        match = next((p for p in list_data_files() if p.name == name), None)
        if match is None:
            raise HTTPException(404, "File nahi mili")
        match.unlink()
        log_step("files.py", "delete", "file_deleted", extra=name)
        reindex()
    return {"deleted": name}
