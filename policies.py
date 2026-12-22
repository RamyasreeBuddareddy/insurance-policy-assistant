"""Persistent storage for uploaded insurance policies.

Each policy gets its own folder and its own FAISS vector index so
answers from different policies can never mix:

data/
  policies.json                    metadata for every policy
  policies/<policy_id>/files/      original uploaded PDF
  policies/<policy_id>/index/      that policy's isolated FAISS index
"""
import json
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path

DATA = Path(os.environ.get("POLICY_DATA_DIR", "data"))
POLICIES_FILE = DATA / "policies.json"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_all() -> dict:
    """Load saved policy metadata dict from disk (empty dict if missing/corrupt)."""
    if POLICIES_FILE.exists():
        try:
            return json.loads(POLICIES_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_all(policies: dict) -> None:
    """Atomically write policy metadata to disk via a temp file rename."""
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = POLICIES_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(policies, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(POLICIES_FILE)


def make_policy_id() -> str:
    """Return a short unique identifier for a policy."""
    return uuid.uuid4().hex[:10]


def create(policies: dict, name: str, filename: str, pages: int = 0, chunks: int = 0,
           policy_id: str | None = None) -> dict:
    """Register a new policy entry and save metadata to disk."""
    pid = policy_id or make_policy_id()
    entry = {
        "id": pid,
        "name": name.strip() or Path(filename).stem,
        "filename": filename,
        "pages": pages,
        "chunks": chunks,
        "created": _now(),
    }
    policies[pid] = entry
    save_all(policies)
    return entry


def delete(policies: dict, policy_id: str) -> bool:
    """Remove a policy's metadata, PDF copy, and isolated FAISS index."""
    existed = policies.pop(policy_id, None) is not None
    shutil.rmtree(DATA / "policies" / policy_id, ignore_errors=True)
    if existed:
        save_all(policies)
    return existed


def policy_dir(policy_id: str) -> Path:
    return DATA / "policies" / policy_id


def index_path(policy_id: str) -> Path:
    return DATA / "policies" / policy_id / "index"


def files_dir(policy_id: str) -> Path:
    p = DATA / "policies" / policy_id / "files"
    p.mkdir(parents=True, exist_ok=True)
    return p


def recent_first(policies: dict) -> list[dict]:
    """Return policy records sorted newest-first."""
    return sorted(policies.values(), key=lambda p: p.get("created", ""), reverse=True)
