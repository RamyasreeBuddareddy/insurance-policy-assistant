"""Shared offline test doubles (no network, no API keys, no model downloads)."""
import hashlib
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import faiss  # noqa: E402, F401
import pytest  # noqa: E402
from fpdf import FPDF  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import api  # noqa: E402
import policies as store  # noqa: E402
import RAG  # noqa: E402


class FakeEmbeddings(Embeddings):
    """Deterministic hashing bag-of-words embeddings for offline FAISS tests."""

    def __init__(self, dim=64):
        self.dim = dim

    def _embed(self, text):
        vec = [0.0] * self.dim
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


class FakeLLM:
    """Scripted fake chat model supporting .invoke()."""

    def __init__(self, invoke_fn):
        self._invoke_fn = invoke_fn
        self.calls = []

    def invoke(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        res = self._invoke_fn(prompt, **kwargs)
        return res if hasattr(res, "content") else SimpleNamespace(content=res)


def make_text_pdf(path: Path, pages: list[str]) -> Path:
    """Create a minimal genuine text PDF with the given page texts."""
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        pdf.multi_cell(0, 6, text)
    pdf.output(str(path))
    return path


def make_blank_pdf(path: Path) -> Path:
    """Create a genuine PDF with one blank (no text) page to simulate a scanned PDF."""
    pdf = FPDF()
    pdf.add_page()
    pdf.output(str(path))
    return path


@pytest.fixture(autouse=True)
def reset_state(monkeypatch, tmp_path):
    """Isolate RAG caches, policy storage, and embeddings for every test."""
    data_dir = tmp_path / "policy_data"
    fake_emb = FakeEmbeddings()

    monkeypatch.setattr(RAG, "_dead_models", set())
    monkeypatch.setattr(RAG, "_llms", {})
    monkeypatch.setattr(RAG, "_embeddings", fake_emb)
    monkeypatch.setattr(RAG, "EMBED_PROVIDER", "local")
    monkeypatch.setattr(RAG, "EMBED_ID", "fake:bow")
    monkeypatch.setattr(RAG, "DEFAULT_MODE", "hybrid")
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1", "m2"])
    monkeypatch.setattr(RAG, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(RAG, "MAX_CONTEXT_CHARS", 0)
    monkeypatch.setattr(RAG, "get_embeddings", lambda: fake_emb)

    monkeypatch.setattr(store, "DATA", data_dir)
    monkeypatch.setattr(store, "POLICIES_FILE", data_dir / "policies.json")
    api.clear_kb_cache()
    yield data_dir
    api.clear_kb_cache()
