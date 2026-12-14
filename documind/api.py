"""DocuMind web API (FastAPI)."""
import os
import re
import threading
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from documind.embeddings import get_embedder
from documind.ingest import ingest_file
from documind.limits import RateLimiter
from documind.llm import get_llm
from documind.loaders import LOADERS
from documind.rag import answer_question
from documind.vectorstore import VectorStore

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_DOCUMENTS = int(os.getenv("MAX_DOCUMENTS", "20"))  # per workspace
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.40"))      # relevance guard threshold
WORKSPACE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # letters, digits, _ and - only

app = FastAPI(title="DocuMind", version="0.1.0",
              description="Ask questions about your documents and get answers with sources.")

embedder = get_embedder()
llm = get_llm()
stores: dict[str, VectorStore] = {}   # one vector store per workspace, kept in memory
lock = threading.Lock()               # one upload/delete at a time, so files are not corrupted
ask_limiter = RateLimiter(int(os.getenv("ASK_LIMIT", "20")), 600)        # questions per 10 min per IP
upload_limiter = RateLimiter(int(os.getenv("UPLOAD_LIMIT", "10")), 3600)  # uploads per hour per IP
AI_DOWN = "The AI service is not available right now. Please try again in a minute."


def get_store(workspace: str) -> VectorStore:
    if not WORKSPACE_PATTERN.match(workspace):
        raise HTTPException(400, "Invalid workspace id")
    if workspace not in stores:
        stores[workspace] = VectorStore(DATA_DIR / workspace, dim=embedder.dim)
    return stores[workspace]


def client_ip(request: Request) -> str:
    # Behind a hosting proxy, the real visitor IP is the first one in X-Forwarded-For.
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=4, ge=1, le=10)  # how many chunks to retrieve


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/documents")
def list_documents(x_workspace: str = Header(default="default")):
    store = get_store(x_workspace)
    return {"documents": store.sources(), "chunks": len(store.chunks)}


@app.post("/api/documents")
def upload_document(request: Request, file: UploadFile = File(...),
                    x_workspace: str = Header(default="default")):
    store = get_store(x_workspace)
    if not upload_limiter.allow(client_ip(request)):
        raise HTTPException(429, "Too many uploads. Please wait a while and try again.")
    name = Path(file.filename or "").name  # keep only the file name, drop any folder path
    if Path(name).suffix.lower() not in LOADERS:
        raise HTTPException(400, f"Unsupported file type. Allowed: {', '.join(LOADERS)}")
    if name not in store.sources() and len(store.sources()) >= MAX_DOCUMENTS:
        raise HTTPException(400, f"Limit reached: at most {MAX_DOCUMENTS} documents. Delete one first.")

    limit = MAX_UPLOAD_MB * 1024 * 1024
    content = file.file.read(limit + 1)  # read at most limit+1 bytes
    if len(content) > limit:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB")

    files_dir = store.folder / "files"
    files_dir.mkdir(exist_ok=True)
    path = files_dir / name
    path.write_bytes(content)

    try:
        with lock:
            added = ingest_file(path, store, embedder)
    except (httpx.HTTPError, RuntimeError):
        raise HTTPException(503, AI_DOWN)
    except Exception as error:
        raise HTTPException(422, f"Could not read this file: {error}")
    return {"document": name, "chunks_added": added}


@app.delete("/api/documents/{name}")
def delete_document(name: str, x_workspace: str = Header(default="default")):
    store = get_store(x_workspace)
    with lock:
        removed = store.remove_source(name)
    if removed == 0:
        raise HTTPException(404, "Document not found")
    (store.folder / "files" / Path(name).name).unlink(missing_ok=True)
    return {"document": name, "chunks_removed": removed}


@app.post("/api/ask")
def ask(body: AskRequest, request: Request, x_workspace: str = Header(default="default")):
    store = get_store(x_workspace)
    if not ask_limiter.allow(client_ip(request)):
        raise HTTPException(429, "Too many questions. Please wait a few minutes and try again.")
    try:
        answer = answer_question(body.question, store, embedder, llm,
                                 k=body.k, min_score=MIN_SCORE)
    except (httpx.HTTPError, RuntimeError):
        raise HTTPException(503, AI_DOWN)
    return {"answer": answer.text, "sources": answer.sources}


# Serve the web page (static/index.html) at http://127.0.0.1:8001/
# This must stay at the END, after all /api routes, so it doesn't hide them.
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")