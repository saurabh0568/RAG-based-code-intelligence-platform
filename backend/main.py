"""FastAPI backend for the RAG Code Intelligence website."""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, llm, rag_engine

app = FastAPI(title="RAG Code Intelligence", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STORE = rag_engine.Store(config.SQLITE_PATH)
STATE_LOCK = threading.Lock()
JOBS: Dict[str, Dict] = {}
ACTIVE: Dict = {"repo": None, "info": None}


# ----------------------------------------------------------------------------
# State persistence
# ----------------------------------------------------------------------------
def _load_state() -> None:
    try:
        if config.STATE_PATH.exists():
            data = json.loads(config.STATE_PATH.read_text(encoding="utf-8"))
            if data.get("repo"):
                ACTIVE["repo"] = data["repo"]
                ACTIVE["info"] = data.get("info")
    except Exception:
        pass


def _save_state() -> None:
    try:
        config.STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        config.STATE_PATH.write_text(
            json.dumps({"repo": ACTIVE["repo"], "info": ACTIVE["info"]}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


_load_state()


# ----------------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------------
class RepoRequest(BaseModel):
    url: str


class ChatRequest(BaseModel):
    traceback: str


# ----------------------------------------------------------------------------
# Background indexing
# ----------------------------------------------------------------------------
def _run_index_job(job_id: str, url: str) -> None:
    def progress(message: str, percent: int) -> None:
        with STATE_LOCK:
            job = JOBS.get(job_id)
            if job:
                job["message"] = message
                job["percent"] = percent

    try:
        with STATE_LOCK:
            JOBS[job_id].update(status="running", message="Starting...", percent=1)
        summary = rag_engine.index_repo(url, STORE, progress)
        with STATE_LOCK:
            ACTIVE["repo"] = summary["name"]
            ACTIVE["info"] = summary
            JOBS[job_id].update(
                status="done", message="Indexing complete.", percent=100, repo=summary
            )
        _save_state()
    except Exception as exc:
        with STATE_LOCK:
            JOBS[job_id].update(status="error", message="Indexing failed.", error=str(exc)[:600])


# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------
@app.get("/api/health")
def health() -> Dict:
    return {"ok": True, "time": time.strftime("%Y-%m-%d %H:%M:%S")}


@app.get("/api/state")
def state() -> Dict:
    return {
        "repo": ACTIVE["repo"],
        "info": ACTIVE["info"],
        "providers": llm.providers_status(),
        "embedding": rag_engine.embedder_info(),
        "tree_sitter": rag_engine._TS_AVAILABLE,
    }


@app.post("/api/repo/index")
def start_index(body: RepoRequest) -> Dict:
    url = (body.url or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="Repository URL is required.")
    if not (url.startswith("http://") or url.startswith("https://") or url.startswith("git@")):
        raise HTTPException(status_code=400, detail="Provide a valid GitHub repository URL.")
    job_id = uuid.uuid4().hex
    with STATE_LOCK:
        JOBS[job_id] = {
            "status": "queued", "message": "Queued...", "percent": 0,
            "url": url, "repo": None, "error": None,
        }
    threading.Thread(target=_run_index_job, args=(job_id, url), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/repo/job/{job_id}")
def job_status(job_id: str) -> Dict:
    with STATE_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return dict(job)


@app.post("/api/reset")
def reset() -> Dict:
    with STATE_LOCK:
        ACTIVE["repo"] = None
        ACTIVE["info"] = None
    _save_state()
    return {"ok": True}


@app.post("/api/chat")
def chat(body: ChatRequest) -> Dict:
    repo = ACTIVE["repo"]
    if not repo:
        raise HTTPException(status_code=400, detail="Index a GitHub repository first.")
    traceback_text = (body.traceback or "").strip()
    if not traceback_text:
        raise HTTPException(status_code=400, detail="Paste a traceback or error first.")

    parsed = rag_engine.parse_error_traceback(traceback_text)
    query = rag_engine.build_query(parsed) or traceback_text[:300]

    retrieval = rag_engine.retrieve(STORE, repo, query, top_k=config.TOP_K)
    items = retrieval["items"]
    if not items:
        raise HTTPException(status_code=404, detail="No chunks found for this repository. Re-index it.")

    fix = llm.generate_fix(traceback_text, parsed, items)
    judge = llm.evaluate_fix(traceback_text, parsed, items, fix.get("code", ""))

    display_items = []
    for it in items:
        d = dict(it)
        d["code"] = (d.get("code") or "")[:4000]
        display_items.append(d)

    return {
        "repo": repo,
        "parsed_error": parsed,
        "query": query,
        "retrieved": display_items,
        "fix": fix,
        "judge": judge,
        "timings": {
            "query_embed_ms": round(retrieval["embed_ms"], 1),
            "retrieval_ms": round(retrieval["retrieval_ms"], 1),
            "pool": retrieval["pool"],
        },
    }


# ----------------------------------------------------------------------------
# Static frontend
# ----------------------------------------------------------------------------
@app.get("/")
def index_page() -> FileResponse:
    return FileResponse(str(config.FRONTEND_DIR / "index.html"))


app.mount("/", StaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)
