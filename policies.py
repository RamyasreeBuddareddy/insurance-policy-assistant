"""Persistent storage for uploaded insurance policies.

Each policy gets its own folder and its own FAISS vector index so
answers from different policies can never mix:

data/
  policies.json                    metadata for every policy (includes sha256)
  policies/<policy_id>/files/      original uploaded PDF
  policies/<policy_id>/index/      that policy's isolated FAISS index
"""
import hashlib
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


def compute_sha256(data: bytes) -> str:
    """Return the hex SHA-256 content hash of raw PDF bytes."""
    return hashlib.sha256(data).hexdigest()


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
           policy_id: str | None = None, sha256: str | None = None) -> dict:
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
    if sha256:
        entry["sha256"] = sha256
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


def resolve_sha256(entry: dict) -> str | None:
    """Return stored SHA-256 hash or compute it lazily from the saved PDF on disk."""
    if entry.get("sha256"):
        return entry["sha256"]
    pid = entry.get("id")
    filename = entry.get("filename")
    if not pid or not filename:
        return None
    pdf_path = DATA / "policies" / pid / "files" / filename
    if not pdf_path.exists():
        return None
    try:
        return compute_sha256(pdf_path.read_bytes())
    except OSError:
        return None


def find_by_sha256(policies: dict, sha256: str) -> dict | None:
    """Return the most recent existing policy whose PDF matches `sha256`."""
    if not sha256:
        return None
    for entry in recent_first(policies):
        if resolve_sha256(entry) == sha256:
            return entry
    return None


def recent_first(policies: dict) -> list[dict]:
    """Return policy records sorted newest-first."""
    return sorted(policies.values(), key=lambda p: p.get("created", ""), reverse=True)


def dedupe_recent_first(policies: dict) -> list[dict]:
    """Return newest-first policies deduplicated by unique id and PDF SHA-256 hash.

    Legacy entries lacking a stored `sha256` are hashed from disk when available.
    """
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    result: list[dict] = []
    for entry in recent_first(policies):
        pid = entry.get("id")
        if not pid or pid in seen_ids:
            continue
        file_hash = resolve_sha256(entry)
        if file_hash and file_hash in seen_hashes:
            continue
        seen_ids.add(pid)
        if file_hash:
            seen_hashes.add(file_hash)
            entry = {**entry, "sha256": file_hash}
        result.append(entry)
    return result
