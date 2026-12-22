"""Insurance Policy Assistant - RAG core engine.

Adapted from an earlier PDF question-answering app (Notes Assistant).

Key pieces:
* load_pdf()             validates and reads ONLY text-based PDFs (rejects non-PDF,
                         empty, corrupted, and scanned/image-only PDFs)
* extract_clause_numbers() detects explicit clause numbers ONLY if the PDF has them
* KnowledgeBase          one isolated FAISS vector index per policy
* Searcher               4 retrieval modes: sim, mmr, hybrid, rerank (+ neighbours)
* answer_policy()        strictly grounded Q&A with exact clause citations or
                         "Not found in this policy."
* compare_policies()     independent side-by-side lookup across two policy indexes

.env settings (all optional except the API key for your chosen provider):
    LLM_PROVIDER=groq          # groq | gemini
    GROQ_API_KEY=...
    GEMINI_API_KEY=...
    RETRIEVAL_MODE=rerank      # sim | mmr | hybrid | rerank
    EMBED_PROVIDER=local       # local | gemini
    CHUNK_SIZE=1000
    CHUNK_OVERLAP=150
    EXPAND_NEIGHBORS=1
"""
import importlib.util
import json
import logging
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
VERSION = "2026-12-22-insurance-rag"
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 150))
DEFAULT_MODE = os.environ.get("RETRIEVAL_MODE", "rerank")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "groq").lower()  # groq | gemini
if LLM_PROVIDER == "groq":
    _models = os.environ.get("GROQ_MODELS", "openai/gpt-oss-120b,llama-3.3-70b-versatile")
else:
    _models = os.environ.get("LLM_MODELS", os.environ.get("LLM_MODEL", "gemini-2.5-flash"))
LLM_MODELS = [m.strip() for m in _models.split(",") if m.strip()]
LLM_MODEL = LLM_MODELS[0]

# Groq has no embedding endpoint, so default to local free embeddings when using Groq.
EMBED_PROVIDER = os.environ.get(
    "EMBED_PROVIDER", "local" if LLM_PROVIDER == "groq" else "gemini"
).lower()  # local | gemini
EMBED_MODEL = "gemini-embedding-001"
LOCAL_EMBED_MODEL = os.environ.get("LOCAL_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_ID = f"gemini:{EMBED_MODEL}" if EMBED_PROVIDER == "gemini" else f"local:{LOCAL_EMBED_MODEL}"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # recommended for bge
MAX_CONTEXT_CHARS = int(os.environ.get("MAX_CONTEXT_CHARS", 9000 if LLM_PROVIDER == "groq" else 0))
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K = 6
EXPAND_NEIGHBORS = os.environ.get("EXPAND_NEIGHBORS", "1") == "1"
EXPAND_TOP_N = 3
EMBED_BATCH = 16
EMBED_TOKENS_PER_MIN = int(os.environ.get("EMBED_TOKENS_PER_MIN", 22000))

MODES = ("sim", "mmr", "hybrid", "rerank")
SUPPORTED_TYPES = ["pdf"]
NOT_FOUND_TEXT = "Not found in this policy."
MIN_PDF_TEXT_CHARS = 15  # below this across an entire PDF usually means scanned/image-only

_embeddings = None


class LocalEmbeddings(Embeddings):
    """Sentence-Transformers model running locally (no API key or rate limit)."""

    def __init__(self, model_name=LOCAL_EMBED_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.prefix = QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts):
        vecs = self.model.encode(
            list(texts), normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return vecs.tolist()

    def embed_query(self, text):
        return self.model.encode(self.prefix + text, normalize_embeddings=True).tolist()


def make_embeddings():
    if EMBED_PROVIDER == "local":
        return LocalEmbeddings()
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = make_embeddings()
    return _embeddings


# ----------------------------------------------------------------------------
# PDF validation, loading, and clause number detection
# ----------------------------------------------------------------------------
# Matches explicit labels like "Clause 3.2", "Section 4.1.2", or "Article 2"
_CLAUSE_KEYWORD_RE = re.compile(
    r"\b(Clause|Section|Article)\s+(\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
# Matches line-start dotted clause headings like "2.1 Exclusions" (never bare integers)
_CLAUSE_DOTTED_RE = re.compile(
    r"(?m)^\s*(\d+(?:\.\d+)+)[.)]?\s+[A-Z]",
)


def extract_clause_numbers(text: str) -> list[str]:
    """Return unique clause numbers found verbatim in `text` (empty list if none).

    Only detects explicit patterns such as 'Clause 3.2', 'Section 4.1', or a
    dotted heading like '2.1 Exclusions'. Never invents a clause number.
    """
    found = []
    seen = set()

    for m in _CLAUSE_KEYWORD_RE.finditer(text or ""):
        label = f"{m.group(1).title()} {m.group(2)}"
        key = label.lower()
        if key not in seen:
            seen.add(key)
            found.append(label)

    for m in _CLAUSE_DOTTED_RE.finditer(text or ""):
        num = m.group(1)
        # Skip if already captured as part of a keyword match like "Clause 2.1"
        if any(f.endswith(f" {num}") for f in found):
            continue
        if num not in seen:
            seen.add(num)
            found.append(num)

    return found


def _doc(text: str, name: str, index: int, label: str, policy_name: str | None = None) -> Document:
    meta = {"source": name, "page": index, "label": label}
    if policy_name:
        meta["policy_name"] = policy_name
    return Document(page_content=text, metadata=meta)


def load_pdf(path, policy_name: str | None = None) -> list[Document]:
    """Validate and load a text-based PDF into one Document per non-empty page.

    Raises ValueError with a clear message for non-PDF, empty, corrupted,
    password-protected, or scanned (image-only) PDFs.
    """
    path = Path(path)
    name = path.name
    ext = path.suffix.lower()

    if ext != ".pdf":
        raise ValueError(
            f"Unsupported file type '{ext or 'none'}'. Only PDF (.pdf) insurance policies are allowed."
        )
    if not path.exists():
        raise ValueError(f"File not found: {name}")
    if path.stat().st_size == 0:
        raise ValueError(f"The uploaded PDF '{name}' is empty (0 bytes).")

    # Verify the file actually starts with a PDF magic header (catches renamed files)
    with path.open("rb") as fh:
        header = fh.read(5)
    if header != b"%PDF-":
        raise ValueError(
            f"Invalid PDF file '{name}': missing PDF header. Please upload a genuine PDF document."
        )

    try:
        raw_pages = PyPDFLoader(str(path)).load()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"Could not read PDF '{name}'. It may be corrupted or password-protected. ({type(exc).__name__})"
        ) from exc

    if not raw_pages:
        raise ValueError(f"The PDF '{name}' has no pages.")

    docs = []
    for i, page_doc in enumerate(raw_pages):
        cleaned = (page_doc.page_content or "").strip()
        if cleaned:
            docs.append(_doc(cleaned, name, i, f"p.{i + 1}", policy_name=policy_name))

    total_chars = sum(len(d.page_content) for d in docs)
    if not docs or total_chars < MIN_PDF_TEXT_CHARS:
        raise ValueError(
            f"No readable text found in '{name}'. It appears to be an empty or scanned image PDF. "
            "Please upload a text-based PDF (OCR is not supported)."
        )

    return docs


def load_file(path, policy_name: str | None = None) -> list[Document]:
    """Alias for load_pdf (kept for compatibility)."""
    return load_pdf(path, policy_name=policy_name)


def loc(doc: Document) -> str:
    """Citation label such as 'p.1'."""
    return doc.metadata.get("label") or f"p.{doc.metadata.get('page', 0) + 1}"


def page_number(doc: Document) -> int:
    """1-based page number."""
    return int(doc.metadata.get("page", 0)) + 1


def src(doc: Document) -> str:
    return os.path.basename(doc.metadata.get("source", "unknown"))


def _key(doc: Document):
    return (src(doc), doc.metadata.get("page"), doc.page_content)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


_TOC_LINE = re.compile(
    r"(?:\.\s?){3,}\s*\d{1,4}\s*$"
    r"|^\s*(?:chapter|section|\d+(?:\.\d+)*)\b.{3,80}\s\d{1,3}\s*$",
    re.IGNORECASE,
)


def _is_toc(doc: Document) -> bool:
    """True for table-of-contents chunks so real policy clauses rank above them."""
    lines = [ln for ln in doc.page_content.splitlines() if ln.strip()]
    if len(lines) < 4:
        return False
    return sum(bool(_TOC_LINE.search(ln)) for ln in lines) / len(lines) >= 0.5


def _transient(msg: str) -> bool:
    return any(t in msg for t in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))


class _Throttle:
    """Keeps Gemini embedding calls under the per-minute token limit."""

    def __init__(self, per_min: int):
        self.per_min = per_min
        self.events = []

    def wait(self, tokens: int, on_wait=None):
        while True:
            now = time.time()
            self.events = [(t, k) for t, k in self.events if now - t < 60]
            used = sum(k for _, k in self.events)
            if not self.events or used + tokens <= self.per_min:
                break
            pause = 60 - (now - self.events[0][0]) + 0.5
            if on_wait:
                on_wait(int(pause) + 1)
            time.sleep(max(pause, 1))
        self.events.append((time.time(), tokens))


_THROTTLE = _Throttle(EMBED_TOKENS_PER_MIN)


# ----------------------------------------------------------------------------
# Searcher: retrieval modes on top of ONE policy's vector index
# ----------------------------------------------------------------------------
class Searcher:
    def __init__(self, vector, embeddings):
        from rank_bm25 import BM25Okapi

        self.vector = vector
        self.embeddings = embeddings
        self.docs = list(vector.docstore._dict.values())
        self._pos = {_key(d): i for i, d in enumerate(self.docs)}
        self.bm25 = BM25Okapi([_tokens(d.page_content) for d in self.docs])
        self._qcache = {}
        self._reranker = None

    def embed(self, query: str):
        if query not in self._qcache:
            self._qcache[query] = self.embeddings.embed_query(query)
        return self._qcache[query]

    def _bm25_top(self, query: str, n: int):
        scores = self.bm25.get_scores(_tokens(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in order[:n] if scores[i] > 0]

    def _hybrid(self, query: str, k: int, pool: int = 20):
        """Reciprocal Rank Fusion (RRF) of dense vector and BM25 keyword rankings."""
        vec = self.vector.similarity_search_by_vector(
            self.embed(query), k=min(pool, len(self.docs))
        )
        kw = self._bm25_top(query, pool)
        fused, by_key = {}, {}
        for ranking in (vec, kw):
            for rank, d in enumerate(ranking, 1):
                dk = _key(d)
                fused[dk] = fused.get(dk, 0.0) + 1.0 / (60 + rank)
                by_key[dk] = d
        best = sorted(fused, key=fused.get, reverse=True)
        return self._drop_toc([by_key[x] for x in best], k)

    @staticmethod
    def _drop_toc(docs, k: int):
        """Prefer real policy clauses over table-of-contents chunks."""
        kept = [d for d in docs if not _is_toc(d)]
        return (kept if len(kept) >= min(k, 3) else docs)[:k]

    def _load_reranker(self):
        if self._reranker is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:
                raise RuntimeError("Rerank mode needs: pip install sentence-transformers") from e
            self._reranker = CrossEncoder(RERANK_MODEL)
        return self._reranker

    def rerank_scores(self, query: str, docs):
        model = self._load_reranker()
        return list(model.predict([(query, d.page_content) for d in docs]))

    def expand(self, docs, top_n: int = EXPAND_TOP_N, max_chars: int = 0):
        """Include chunks before/after top hits (same file only) in reading order."""
        order = [self._pos[_key(d)] for d in docs if _key(d) in self._pos]
        neighbours = []
        for d in docs[:top_n]:
            i = self._pos.get(_key(d))
            if i is None:
                continue
            for j in (i - 1, i + 1):
                if 0 <= j < len(self.docs) and src(self.docs[j]) == src(self.docs[i]):
                    neighbours.append(j)
        chosen, used = [], 0
        for i in order + neighbours:
            if i in chosen:
                continue
            size = len(self.docs[i].page_content)
            if max_chars and chosen and used + size > max_chars:
                continue
            chosen.append(i)
            used += size
        return [self.docs[i] for i in sorted(chosen)]

    def search(self, query: str, mode: str = DEFAULT_MODE, k: int = TOP_K):
        k = min(k, len(self.docs))
        if mode == "sim":
            docs = self.vector.similarity_search_by_vector(
                self.embed(query), k=min(k + 8, len(self.docs))
            )
            return self._drop_toc(docs, k)
        if mode == "mmr":
            docs = self.vector.max_marginal_relevance_search_by_vector(
                self.embed(query), k=k, fetch_k=min(30, len(self.docs)), lambda_mult=0.7
            )
            return self._drop_toc(docs, k)
        if mode == "hybrid":
            return self._hybrid(query, k)
        if mode == "rerank":
            cands = self._hybrid(query, 20)
            scores = self.rerank_scores(query, cands)
            ranked = sorted(zip(scores, cands), key=lambda x: x[0], reverse=True)
            return [d for _, d in ranked[:k]]
        raise ValueError(f"Unknown mode {mode!r}; choose from {MODES}")


def rerank_available() -> bool:
    """Fast check without importing PyTorch/Transformers during /health requests."""
    return importlib.util.find_spec("sentence_transformers") is not None


# ----------------------------------------------------------------------------
# KnowledgeBase: isolated FAISS vector index for ONE insurance policy
# ----------------------------------------------------------------------------
class KnowledgeBase:
    def __init__(
        self,
        path,
        embeddings=None,
        chunk_size: int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP,
        embed_id: str | None = None,
        rate_limited: bool | None = None,
    ):
        self.path = Path(path)
        self.embeddings = embeddings or get_embeddings()
        self.embed_id = embed_id or EMBED_ID
        self.rate_limited = (EMBED_PROVIDER == "gemini") if rate_limited is None else rate_limited
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=overlap
        )
        self.vector = None
        self.stale = False  # True if saved index used a different embedding model
        self._searcher = None
        if (self.path / "index.faiss").exists():
            if self._saved_embed_id() != self.embed_id:
                self.stale = True
            else:
                # Only load indexes created locally by this application.
                self.vector = FAISS.load_local(
                    str(self.path), self.embeddings, allow_dangerous_deserialization=True
                )

    def _saved_embed_id(self):
        meta = self.path / "embed.json"
        if meta.exists():
            try:
                return json.loads(meta.read_text(encoding="utf-8")).get("id")
            except json.JSONDecodeError:
                return None
        return None

    def files(self) -> list[str]:
        seen = []
        if self.vector is not None:
            for d in self.vector.docstore._dict.values():
                if src(d) not in seen:
                    seen.append(src(d))
        return seen

    def chunk_count(self, name: str | None = None) -> int:
        if self.vector is None:
            return 0
        return sum(
            1 for d in self.vector.docstore._dict.values() if name is None or src(d) == name
        )

    @property
    def searcher(self):
        if self.vector is None or not self.vector.docstore._dict:
            return None
        if self._searcher is None:
            self._searcher = Searcher(self.vector, self.embeddings)
        return self._searcher

    def _add_batch(self, batch, on_wait=None):
        tokens = int(sum(len(d.page_content) for d in batch) / 3)
        for attempt in range(8):
            if self.rate_limited:
                _THROTTLE.wait(tokens, on_wait)
            try:
                if self.vector is None:
                    self.vector = FAISS.from_documents(batch, self.embeddings)
                else:
                    self.vector.add_documents(batch)
                return
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if attempt == 7 or not _transient(msg):
                    raise
                m = re.search(r"retry in ([\d.]+)\s*s", msg)
                pause = float(m.group(1)) + 2 if m else 2 ** min(attempt + 1, 5)
                if on_wait:
                    on_wait(int(pause))
                time.sleep(pause)

    def _save(self):
        self._searcher = None
        if self.vector is None or not self.vector.docstore._dict:
            self.reset()
            return
        self.path.mkdir(parents=True, exist_ok=True)
        self.vector.save_local(str(self.path))
        (self.path / "embed.json").write_text(json.dumps({"id": self.embed_id}), encoding="utf-8")

    def add_file(self, path, policy_name: str | None = None, progress=None, on_wait=None) -> int:
        """Validate, chunk, embed, and save one PDF. Rolls back on failure."""
        pages = load_pdf(path, policy_name=policy_name)
        chunks = self.splitter.split_documents(pages)
        # Attach explicit clause numbers to chunk metadata ONLY when found in chunk text
        for ch in chunks:
            clauses = extract_clause_numbers(ch.page_content)
            if clauses:
                ch.metadata["clauses"] = clauses

        name = src(chunks[0])
        if name in self.files():
            raise ValueError(f"'{name}' is already indexed in this policy store.")
        try:
            for i in range(0, len(chunks), EMBED_BATCH):
                self._add_batch(chunks[i:i + EMBED_BATCH], on_wait)
                if progress:
                    progress(min(i + EMBED_BATCH, len(chunks)), len(chunks))
        except Exception:
            self._remove(name)
            raise
        self._save()
        return len(chunks)

    def _remove(self, name: str):
        if self.vector is None:
            return
        ids = [i for i, d in self.vector.docstore._dict.items() if src(d) == name]
        if ids:
            self.vector.delete(ids)

    def remove_file(self, name: str):
        self._remove(name)
        self._save()

    def reset(self):
        """Delete saved index files."""
        for f in ("index.faiss", "index.pkl", "embed.json"):
            (self.path / f).unlink(missing_ok=True)
        self.vector, self._searcher, self.stale = None, None, False


# ----------------------------------------------------------------------------
# LLM layer (fallback, rate-limit wait, secret redaction, 413 shrinking)
# ----------------------------------------------------------------------------
_llms = {}


def get_llm(name: str):
    if name not in _llms:
        if LLM_PROVIDER == "groq":
            from langchain_groq import ChatGroq

            _llms[name] = ChatGroq(
                model=name,
                temperature=0.0,  # deterministic answers help prevent guessing on policy terms
                max_tokens=int(os.environ.get("GROQ_MAX_TOKENS", 3000)),
            )
        else:
            from langchain_google_genai import ChatGoogleGenerativeAI

            _llms[name] = ChatGoogleGenerativeAI(model=name, temperature=0.0)
    return _llms[name]


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, str):
                parts.append(b)
            elif isinstance(b, dict):
                if b.get("type") in ("thinking", "reasoning"):
                    continue
                if isinstance(b.get("text"), str):
                    parts.append(b["text"])
        return "".join(parts)
    return ""


def get_text(response) -> str:
    """Return plain text of a reply with <think>...</think> reasoning stripped."""
    c = _extract_text(response.content)
    return re.sub(r"<think>.*?(?:</think>|$)", "", c, flags=re.DOTALL).strip()


class _ThinkFilter:
    """Streaming state machine that strips <think>...</think> across chunk boundaries."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self):
        self.in_think = False
        self.buf = ""

    @staticmethod
    def _prefix_len(text: str, tag: str) -> int:
        max_len = min(len(text), len(tag) - 1)
        for n in range(max_len, 0, -1):
            if text.endswith(tag[:n]):
                return n
        return 0

    def feed(self, piece: str) -> str:
        self.buf += piece
        out = []
        while self.buf:
            if not self.in_think:
                idx = self.buf.find(self._OPEN)
                if idx != -1:
                    if idx:
                        out.append(self.buf[:idx])
                    self.buf = self.buf[idx + len(self._OPEN):]
                    self.in_think = True
                    continue
                keep = self._prefix_len(self.buf, self._OPEN)
                emit_len = len(self.buf) - keep
                if emit_len > 0:
                    out.append(self.buf[:emit_len])
                    self.buf = self.buf[emit_len:]
                break
            idx = self.buf.find(self._CLOSE)
            if idx != -1:
                self.buf = self.buf[idx + len(self._CLOSE):]
                self.in_think = False
                continue
            keep = self._prefix_len(self.buf, self._CLOSE)
            self.buf = self.buf[len(self.buf) - keep:] if keep else ""
            break
        return "".join(out)

    def flush(self) -> str:
        if self.in_think:
            self.buf = ""
            return ""
        rem, self.buf = self.buf, ""
        return rem


def _retry_seconds(msg: str):
    m = re.search(r"(?:try again|retry) in ([\d.]+)ms", msg)
    if m:
        return float(m.group(1)) / 1000
    m = re.search(r"(?:try again|retry) in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", msg)
    if m and any(m.groups()):
        h, mi, sec = (float(x) if x else 0.0 for x in m.groups())
        return h * 3600 + mi * 60 + sec
    return None


_dead_models = set()

_SECRET_PATTERNS = re.compile(
    r"(?:gsk_[A-Za-z0-9]+|AIza[0-9A-Za-z_-]+|sk-[A-Za-z0-9_-]+|Bearer\s+\S+)"
)


def _redact_secrets(msg: str) -> str:
    return _SECRET_PATTERNS.sub("[REDACTED]", msg)


def _short_error(msg: str) -> str:
    clean = _redact_secrets(msg)
    nums = re.search(r"Limit (\d+), Requested (\d+)", clean)
    extra = f" [limit {nums.group(1)} tokens, requested {nums.group(2)}]" if nums else ""
    return clean[:160] + extra


def _handle_llm_error(name: str, msg: str, attempt: int, retries: int) -> bool:
    if "model_not_found" in msg or "does not exist" in msg or "decommissioned" in msg:
        _dead_models.add(name)
        logger.warning("Marking unavailable model as dead: %s", name)
        return False
    delay = _retry_seconds(msg) if ("429" in msg or "RATE" in msg.upper()) else None
    if delay is not None and delay <= 40 and attempt < retries - 1:
        time.sleep(delay + 1)
        return True
    if "503" in msg and attempt < retries - 1:
        time.sleep(2 ** (attempt + 1))
        return True
    return False


def call_llm(prompt: str, retries: int = 3, max_tokens: int | None = None) -> str:
    """Call each configured model in order until one returns a non-empty answer."""
    errors = []
    for name in LLM_MODELS:
        if name in _dead_models:
            errors.append(f"[{name}] not available for this key (skipped)")
            continue
        for attempt in range(retries):
            try:
                extra = {"max_tokens": max_tokens} if (max_tokens and LLM_PROVIDER == "groq") else {}
                text = get_text(get_llm(name).invoke(prompt, **extra))
                if text.strip():
                    return text
                errors.append(f"[{name}] returned an empty reply")
                break
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if _handle_llm_error(name, msg, attempt, retries):
                    continue
                errors.append(f"[{name}] {_short_error(msg)}")
                break
    return "All models failed:\n" + "\n".join(errors)


def stream_llm(prompt: str, retries: int = 3, max_tokens: int | None = None):
    """Stream text pieces from the first working model, stripping <think> tags."""
    errors = []
    for name in LLM_MODELS:
        if name in _dead_models:
            errors.append(f"[{name}] not available for this key (skipped)")
            continue
        for attempt in range(retries):
            yielded = False
            lead = ""
            filt = _ThinkFilter()
            try:
                extra = {"max_tokens": max_tokens} if (max_tokens and LLM_PROVIDER == "groq") else {}
                for chunk in get_llm(name).stream(prompt, **extra):
                    raw = _extract_text(getattr(chunk, "content", chunk))
                    if not raw:
                        continue
                    out = filt.feed(raw)
                    if not out:
                        continue
                    if not yielded:
                        lead += out
                        if lead.strip():
                            yielded = True
                            yield lead
                            lead = ""
                    else:
                        yield out
                tail = filt.flush()
                if tail:
                    if not yielded:
                        lead += tail
                        if lead.strip():
                            yielded = True
                            yield lead
                    else:
                        yield tail
                if yielded:
                    return
                errors.append(f"[{name}] returned an empty reply")
                break
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if yielded:
                    yield f"\n\n[The answer was cut off: {_short_error(msg)}]"
                    return
                if _handle_llm_error(name, msg, attempt, retries):
                    continue
                errors.append(f"[{name}] {_short_error(msg)}")
                break
    raise RuntimeError("All models failed:\n" + "\n".join(errors))


# ----------------------------------------------------------------------------
# Prompts, retrieval, Q&A, and comparison
# ----------------------------------------------------------------------------
def format_context(docs, policy_name: str | None = None) -> str:
    """Format retrieved policy excerpts with policy name, page number, and optional clause."""
    blocks = []
    for d in docs:
        name = policy_name or d.metadata.get("policy_name") or src(d)
        clauses = extract_clause_numbers(d.page_content)
        clause_tag = f", {', '.join(clauses)}" if clauses else ""
        blocks.append(f"[{name} {loc(d)}{clause_tag}]\n{d.page_content}")
    return "\n\n".join(blocks)


def _history_text(history, turns: int = 2) -> str:
    msgs = [m for m in (history or []) if m.get("role") in ("user", "assistant")][-turns * 2:]
    return "\n".join(f"{m['role'].title()}: {m['content'][:600]}" for m in msgs)


_FOLLOWUP = re.compile(
    r"\b(it|its|that|this|they|them|their|those|these|more|also|again|else|"
    r"same|above|previous|former|latter)\b|^\s*(and|but|so|then|why|how about|what about)\b",
    re.IGNORECASE,
)


def _retrieval_query(query: str, history) -> str:
    if history and len(query.split()) < 8 and _FOLLOWUP.search(query):
        prev = [m["content"] for m in history if m.get("role") == "user"]
        if prev:
            return f"{prev[-1]} {query}"
    return query


def ask_prompt(query: str, docs, policy_name: str | None = None, history=None, retry: bool = False) -> str:
    """Build a strict, citation-requiring prompt for a single insurance policy."""
    convo = _history_text(history)
    label = policy_name or (src(docs[0]) if docs else "this policy")
    return (
        f"You are an insurance policy assistant analyzing ONLY '{label}'.\n"
        "Answer using ONLY the policy excerpts below and NO outside knowledge. NEVER guess.\n"
        "Rules:\n"
        f"1. Cite every factual claim as [{label} p.N]. Include a clause number ONLY if it appears verbatim in the excerpt.\n"
        "2. State exact limits, durations, waiting periods, exclusions, and claim conditions from the text.\n"
        f"3. If the excerpts do not answer the question, reply EXACTLY: {NOT_FOUND_TEXT}\n"
        "4. If the excerpts only partially answer the question, report what is stated and clearly note what is not found.\n"
        "5. A table of contents is not an answer.\n"
        + (
            "6. This is a second attempt with wider context: read all excerpts carefully before answering.\n"
            if retry
            else ""
        )
        + "\n"
        + (f"Conversation so far:\n{convo}\n\n" if convo else "")
        + f"Policy excerpts:\n{format_context(docs, policy_name=label)}\n\nQuestion: {query}"
    )


def compare_topic_prompt(topic: str, policy_name: str, docs) -> str:
    """Prompt that extracts what ONE policy states about a comparison topic."""
    return (
        f"Summarize what the insurance policy '{policy_name}' states about: {topic}\n"
        "Use ONLY the policy excerpts below. NEVER guess or add outside knowledge.\n"
        "Use concise bullet points covering limits, waiting periods, exclusions, or conditions stated.\n"
        f"Cite each point as [{policy_name} p.N] (include a clause number ONLY if written in the excerpt).\n"
        f"If the excerpts do not address '{topic}', reply EXACTLY: {NOT_FOUND_TEXT}\n\n"
        f"Policy excerpts:\n{format_context(docs, policy_name=policy_name)}"
    )


def is_not_found(text: str) -> bool:
    """True when the model explicitly replied that the answer is not in this policy."""
    return bool(re.match(r"^\s*not found in this policy\.?\s*$", text or "", re.IGNORECASE))


def retrieve(kb: KnowledgeBase, query: str, mode: str = DEFAULT_MODE, history=None,
             k: int = TOP_K, expand: bool = True, max_chars: int | None = None):
    searcher = kb.searcher
    if searcher is None:
        return []
    q = _retrieval_query(query, history)
    try:
        docs = searcher.search(q, mode=mode, k=k)
    except RuntimeError:
        docs = searcher.search(q, mode="hybrid", k=k)
    cap = MAX_CONTEXT_CHARS if max_chars is None else max_chars
    if EXPAND_NEIGHBORS and expand:
        return searcher.expand(docs, max_chars=cap)
    return searcher.expand(docs, top_n=0, max_chars=cap) if cap else docs


def too_large(text: str) -> bool:
    return text.startswith("All models failed") and (
        "413" in text or "Request too large" in text or "reduce your message size" in text
    )


_SHRINK_ATTEMPTS = (
    (None, True, None),
    (4000, True, 1500),
    (2000, False, 800),
    (1000, False, 500),
)


def _shrinking(run):
    for cap, use_history, mt in _SHRINK_ATTEMPTS:
        text, docs = run(cap, use_history, mt)
        if not too_large(text):
            break
    return text, docs


def answer(kb: KnowledgeBase, query: str, mode: str = DEFAULT_MODE, history=None,
           policy_name: str | None = None):
    """Return (answer_text, retrieved_docs) for a single policy."""
    if kb.searcher is None:
        return NOT_FOUND_TEXT, []

    def run(cap, use_history, mt):
        h = history if use_history else None
        docs = retrieve(kb, query, mode, h, max_chars=cap)
        return call_llm(ask_prompt(query, docs, policy_name=policy_name, history=h), max_tokens=mt), docs

    text, docs = _shrinking(run)
    if is_not_found(text) and docs:
        wider = retrieve(kb, query, mode, history, k=TOP_K * 2)
        if {_key(d) for d in wider} != {_key(d) for d in docs}:
            text2 = call_llm(ask_prompt(query, wider, policy_name=policy_name, history=history, retry=True))
            if not text2.startswith("All models failed"):
                return text2, wider
    return text, docs


def kb_has_clause_numbers(kb: KnowledgeBase) -> bool:
    """Return True if any chunk in this policy's index contains explicit clause numbers."""
    if kb.vector is None:
        return False
    for d in kb.vector.docstore._dict.values():
        if d.metadata.get("clauses") or extract_clause_numbers(d.page_content):
            return True
    return False


def _build_answer_result(policy_name: str, text: str, docs, has_clause_numbers: bool | None = None) -> dict:
    failed = text.startswith("All models failed")
    not_found = (not failed) and is_not_found(text)
    if failed or not_found:
        sources = []
    else:
        sources = to_sources(cited_sources(text, docs, policy_name=policy_name), policy_name=policy_name)
    return {
        "policy_name": policy_name,
        "answer": text,
        "not_found": not_found,
        "failed": failed,
        "sources": sources,
        "has_clause_numbers": has_clause_numbers,
    }


def answer_policy(kb: KnowledgeBase, policy_name: str, query: str,
                  mode: str = DEFAULT_MODE, history=None) -> dict:
    """Answer a question against ONE policy index and return structured citations."""
    text, docs = answer(kb, query, mode=mode, history=history, policy_name=policy_name)
    return _build_answer_result(policy_name, text, docs, has_clause_numbers=kb_has_clause_numbers(kb))


def compare_policies(kb_a: KnowledgeBase, name_a: str, kb_b: KnowledgeBase, name_b: str,
                     topic: str, mode: str = DEFAULT_MODE) -> dict:
    """Compare two policies on a topic using completely separate index lookups."""
    def query_one(kb: KnowledgeBase, name: str) -> dict:
        has_clauses = kb_has_clause_numbers(kb)
        if kb.searcher is None:
            return _build_answer_result(name, NOT_FOUND_TEXT, [], has_clause_numbers=has_clauses)

        def run(cap, _use_history, mt):
            docs = retrieve(kb, topic, mode=mode, k=8, max_chars=cap)
            return call_llm(compare_topic_prompt(topic, name, docs), max_tokens=mt), docs

        text, docs = _shrinking(run)
        return _build_answer_result(name, text, docs, has_clause_numbers=has_clauses)

    return {
        "topic": topic,
        "policy_a": query_one(kb_a, name_a),
        "policy_b": query_one(kb_b, name_b),
    }


# ----------------------------------------------------------------------------
# Citation helpers
# ----------------------------------------------------------------------------
def cited_sources(text: str, docs, policy_name: str | None = None):
    """Return chunks whose page label (p.N) appears in `text` (falls back to all docs).

    Uses a strict digit boundary so citing 'p.10' never falsely matches 'p.1'.
    """
    low = (text or "").lower()
    exact_hits = []
    page_hits = []

    for d in docs:
        lbl = loc(d).lower()
        page_match = bool(re.search(rf"(?<![\w.]){re.escape(lbl)}(?!\d)", low))
        if not page_match:
            continue
        page_hits.append(d)
        name = (policy_name or d.metadata.get("policy_name") or "").lower()
        if src(d).lower() in low or (name and name in low):
            exact_hits.append(d)

    return exact_hits or page_hits or list(docs)


def to_sources(docs, policy_name: str | None = None) -> list[dict]:
    """Convert Documents to clean JSON-ready citation dictionaries.

    `clause` is included (non-None) ONLY when an explicit clause number exists
    verbatim in the chunk text.
    """
    out = []
    for d in docs:
        clauses = extract_clause_numbers(d.page_content)
        out.append({
            "policy_name": policy_name or d.metadata.get("policy_name") or src(d),
            "file": src(d),
            "page": page_number(d),
            "loc": loc(d),
            "clause": ", ".join(clauses) if clauses else None,
            "clauses": clauses,
            "text": d.page_content,
        })
    return out
