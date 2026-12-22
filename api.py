"""FastAPI backend for the Insurance Policy Assistant - RAG.

Exposes REST endpoints for:
* GET    /                  - root status check
* POST   /policies/upload   - validate & index one policy PDF into its own FAISS store
* GET    /policies          - list uploaded policies
* DELETE /policies/{id}     - remove a policy and its isolated index
* POST   /ask               - ask a question against ONE policy with citations
* POST   /compare           - compare TWO policies side by side on a topic
* GET    /health            - backend status & active configuration

Run locally:
    uvicorn api:app --reload --host 127.0.0.1 --port 8002
"""
import logging
import os
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import policies as store
import RAG

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Insurance Policy Assistant API",
    description="RAG backend for uploading, querying, and comparing insurance policy PDFs.",
    version="1.0.0",
    docs_url="/docs",
    openapi_url="/openapi.json",
)

# Configure CORS for local frontend access (override via CORS_ORIGINS in .env)
_default_origins = (
    "http://localhost:8501,http://127.0.0.1:8501,"
    "http://localhost:8502,http://127.0.0.1:8502,"
    "http://localhost:3000,http://127.0.0.1:3000,"
    "http://localhost:5173,http://127.0.0.1:5173"
)
_cors_origins = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", _default_origins).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials="*" not in _cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory cache of loaded KnowledgeBase objects keyed by policy_id
_kb_cache: dict[str, RAG.KnowledgeBase] = {}


def clear_kb_cache(policy_id: Optional[str] = None) -> None:
    """Clear one or all cached KnowledgeBase handles (useful on delete or in tests)."""
    if policy_id is None:
        _kb_cache.clear()
    else:
        _kb_cache.pop(policy_id, None)


def _get_kb(policy_id: str) -> RAG.KnowledgeBase:
    if policy_id not in _kb_cache:
        _kb_cache[policy_id] = RAG.KnowledgeBase(store.index_path(policy_id))
    return _kb_cache[policy_id]


def _validate_mode(mode: Optional[str]) -> str:
    chosen = (mode or RAG.DEFAULT_MODE).lower().strip()
    if chosen not in RAG.MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid retrieval mode '{chosen}'. Choose from: {', '.join(RAG.MODES)}.",
        )
    return chosen


def _require_policy(policy_id: str) -> tuple[dict, RAG.KnowledgeBase]:
    all_policies = store.load_all()
    meta = all_policies.get(policy_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Policy '{policy_id}' not found.")
    kb = _get_kb(policy_id)
    if kb.stale:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Policy '{meta['name']}' was indexed with a different embedding model. "
                "Please delete and re-upload the PDF."
            ),
        )
    return meta, kb


# ----------------------------------------------------------------------------
# Pydantic request / response schemas
# ----------------------------------------------------------------------------
class Citation(BaseModel):
    policy_name: str
    file: str
    page: int
    loc: str
    clause: Optional[str] = None
    clauses: list[str] = Field(default_factory=list)
    text: str


class PolicyInfo(BaseModel):
    id: str
    name: str
    filename: str
    pages: int
    chunks: int
    created: str
    sha256: Optional[str] = None
    already_indexed: bool = False


class HistoryMessage(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    policy_id: str
    question: str
    mode: Optional[str] = None
    history: list[HistoryMessage] = Field(default_factory=list)


class PolicyAnswer(BaseModel):
    policy_id: str
    policy_name: str
    answer: str
    not_found: bool
    failed: bool = False
    has_clause_numbers: Optional[bool] = None
    sources: list[Citation] = Field(default_factory=list)
    disclaimer: str = (
        "Informational only. Always verify details against the insurer's official policy document."
    )


class CompareRequest(BaseModel):
    policy_a_id: str
    policy_b_id: str
    topic: str
    mode: Optional[str] = None


class CompareResponse(BaseModel):
    topic: str
    policy_a: PolicyAnswer
    policy_b: PolicyAnswer
    disclaimer: str = (
        "Informational only. Always verify details against the insurers' official policy documents."
    )


# ----------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "message": "API is running successfully",
        "status": "success",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm_provider": RAG.LLM_PROVIDER,
        "llm_models": RAG.LLM_MODELS,
        "embed_provider": RAG.EMBED_PROVIDER,
        "embed_id": RAG.EMBED_ID,
        "retrieval_mode": RAG.DEFAULT_MODE,
        "rerank_available": RAG.rerank_available(),
    }


@app.get("/policies", response_model=list[PolicyInfo])
def list_policies():
    return store.dedupe_recent_first(store.load_all())


def _index_uploaded_pdf(pid: str, dest: Path, raw_name: str, display_name: str, file_hash: str) -> dict:
    """Blocking PDF validation + FAISS embedding helper run in a worker thread."""
    pages = RAG.load_pdf(dest, policy_name=display_name)
    kb = RAG.KnowledgeBase(store.index_path(pid))
    chunk_count = kb.add_file(dest, policy_name=display_name)
    _kb_cache[pid] = kb

    all_policies = store.load_all()
    return store.create(
        all_policies,
        name=display_name,
        filename=raw_name,
        pages=len(pages),
        chunks=chunk_count,
        policy_id=pid,
        sha256=file_hash,
    )


@app.post("/policies/upload", response_model=PolicyInfo, status_code=201)
async def upload_policy(
    file: UploadFile = File(...),
    policy_name: Optional[str] = Form(default=None),
):
    """Validate an uploaded PDF and index it into its own isolated FAISS store.

    Deduplicates by PDF content SHA-256 hash: re-uploading identical PDF bytes
    returns HTTP 200 with the existing record (`already_indexed: true`) rather
    than creating a duplicate policy card or duplicate index.
    """
    raw_name = Path(file.filename or "").name
    if not raw_name:
        raise HTTPException(status_code=400, detail="Missing filename on uploaded file.")
    if Path(raw_name).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file '{raw_name}'. Only PDF (.pdf) insurance policies are allowed."
            ),
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail=f"The uploaded PDF '{raw_name}' is empty (0 bytes).")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid PDF file '{raw_name}': missing PDF header. Please upload a genuine PDF document.",
        )

    file_hash = store.compute_sha256(data)
    existing = store.find_by_sha256(store.load_all(), file_hash)
    if existing is not None:
        merged = {**existing, "sha256": existing.get("sha256") or file_hash, "already_indexed": True}
        payload = PolicyInfo(**merged)
        return JSONResponse(status_code=200, content=payload.model_dump())

    pid = store.make_policy_id()
    display_name = (policy_name or "").strip() or Path(raw_name).stem.replace("_", " ").strip()
    dest = store.files_dir(pid) / raw_name
    dest.write_bytes(data)

    try:
        # Run blocking PDF parsing + embedding off the asyncio event loop so /health stays responsive
        return await run_in_threadpool(_index_uploaded_pdf, pid, dest, raw_name, display_name, file_hash)
    except ValueError as exc:
        shutil.rmtree(store.policy_dir(pid), ignore_errors=True)
        clear_kb_cache(pid)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(store.policy_dir(pid), ignore_errors=True)
        clear_kb_cache(pid)
        logger.warning("Failed to index %s: %s", raw_name, RAG._redact_secrets(str(exc)))
        raise HTTPException(
            status_code=500,
            detail=f"Could not index '{raw_name}': {RAG._short_error(str(exc))}",
        ) from exc


@app.delete("/policies/{policy_id}")
def delete_policy(policy_id: str):
    all_policies = store.load_all()
    if not store.delete(all_policies, policy_id):
        raise HTTPException(status_code=404, detail=f"Policy '{policy_id}' not found.")
    clear_kb_cache(policy_id)
    return {"deleted": policy_id}


@app.post("/ask", response_model=PolicyAnswer)
def ask_policy(req: AskRequest):
    """Answer a question using ONLY the selected policy's isolated FAISS index."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    mode = _validate_mode(req.mode)
    meta, kb = _require_policy(req.policy_id)

    history = [m.model_dump() for m in req.history] if req.history else None
    res = RAG.answer_policy(kb, meta["name"], question, mode=mode, history=history)
    return PolicyAnswer(
        policy_id=req.policy_id,
        policy_name=meta["name"],
        answer=res["answer"],
        not_found=res["not_found"],
        failed=res["failed"],
        has_clause_numbers=res.get("has_clause_numbers"),
        sources=res["sources"],
    )


@app.post("/compare", response_model=CompareResponse)
def compare_policies(req: CompareRequest):
    """Compare two policies side by side on a chosen topic using separate index lookups."""
    topic = req.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Comparison topic cannot be empty.")
    if req.policy_a_id == req.policy_b_id:
        raise HTTPException(status_code=400, detail="Please choose two different policies to compare.")
    mode = _validate_mode(req.mode)

    meta_a, kb_a = _require_policy(req.policy_a_id)
    meta_b, kb_b = _require_policy(req.policy_b_id)

    res = RAG.compare_policies(kb_a, meta_a["name"], kb_b, meta_b["name"], topic, mode=mode)
    return CompareResponse(
        topic=topic,
        policy_a=PolicyAnswer(
            policy_id=req.policy_a_id,
            policy_name=meta_a["name"],
            answer=res["policy_a"]["answer"],
            not_found=res["policy_a"]["not_found"],
            failed=res["policy_a"]["failed"],
            has_clause_numbers=res["policy_a"].get("has_clause_numbers"),
            sources=res["policy_a"]["sources"],
        ),
        policy_b=PolicyAnswer(
            policy_id=req.policy_b_id,
            policy_name=meta_b["name"],
            answer=res["policy_b"]["answer"],
            not_found=res["policy_b"]["not_found"],
            failed=res["policy_b"]["failed"],
            has_clause_numbers=res["policy_b"].get("has_clause_numbers"),
            sources=res["policy_b"]["sources"],
        ),
    )
