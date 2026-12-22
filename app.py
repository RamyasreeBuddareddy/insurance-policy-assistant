"""Insurance Policy Assistant - RAG (Streamlit frontend).

Premium dark SaaS dashboard UI calling the existing FastAPI backend (`api.py`)
for PDF upload, isolated single-policy Q&A, and side-by-side policy comparison.
Adapted from an earlier PDF question-answering app (Notes Assistant).
"""
import html
import re

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import api_client

load_dotenv()

st.set_page_config(
    page_title="Insurance Policy Assistant",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

ASK_QUICK_TOPICS = [
    ("Coverage", ":material/verified_user:", "What does this policy say about coverage?"),
    ("Exclusions", ":material/block:", "What does this policy say about exclusions?"),
    ("Waiting Periods", ":material/schedule:", "What are the waiting periods in this policy?"),
    ("Claim Conditions", ":material/receipt_long:", "What are the claim conditions and deadlines?"),
]

COMPARE_TOPICS = [
    "Coverage",
    "Exclusions",
    "Deductibles",
    "Co-payment",
    "Waiting periods",
    "Claim conditions",
    "Premium",
    "Custom",
]
RETRIEVAL_MODES = ("rerank", "hybrid", "mmr", "sim")

# ----------------------------------------------------------------------------
# Premium Dark SaaS CSS (charcoal + dark navy + blue/violet accents)
# ----------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
  :root {
    --ipa-bg: #070B14;
    --ipa-navy: #0F1629;
    --ipa-navy-2: #151E35;
    --ipa-border: #1E2A45;
    --ipa-border-hover: #3B4E7A;
    --ipa-text: #F1F5F9;
    --ipa-muted: #94A3B8;
    --ipa-indigo: #6366F1;
    --ipa-violet: #8B5CF6;
    --ipa-blue: #3B82F6;
    --ipa-indigo-soft: rgba(99, 102, 241, 0.14);
    --ipa-blue-soft: rgba(59, 130, 246, 0.14);
    --ipa-green: #10B981;
    --ipa-green-soft: rgba(16, 185, 129, 0.14);
    --ipa-red: #EF4444;
    --ipa-red-soft: rgba(239, 68, 68, 0.14);
  }

  /* Keep top overlay header transparent so hero heading is never clipped */
  [data-testid="stHeader"] {
    background: transparent !important;
  }
  [data-testid="stMainBlockContainer"], .block-container {
    padding-top: 3.75rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1220px;
  }
  [data-testid="stAppDeployButton"], .stAppDeployButton {
    display: none !important;
  }

  /* Sidebar subtle gradient backdrop */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A0F1E 0%, #080C17 100%) !important;
    border-right: 1px solid var(--ipa-border) !important;
  }

  /* Sidebar brand block */
  .ipa-brand {
    display: flex;
    align-items: center;
    gap: 0.72rem;
    padding: 0.25rem 0 0.45rem 0;
  }
  .ipa-brand-icon {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 50%, #3B82F6 100%);
    box-shadow: 0 6px 18px rgba(99, 102, 241, 0.35);
    flex-shrink: 0;
  }
  .ipa-brand-check {
    width: 14px;
    height: 8px;
    border-left: 2.8px solid #FFFFFF;
    border-bottom: 2.8px solid #FFFFFF;
    transform: rotate(-45deg);
    margin-top: -3px;
  }
  .ipa-brand-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.2;
    letter-spacing: -0.015em;
  }
  .ipa-brand-sub {
    font-size: 0.73rem;
    color: var(--ipa-muted);
    line-height: 1.3;
    margin-top: 2px;
  }

  /* Backend connection status pill */
  .ipa-status {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.45rem;
    padding: 0.42rem 0.75rem;
    border-radius: 10px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 0.5rem 0 0.85rem 0;
    border: 1px solid transparent;
    box-sizing: border-box;
  }
  .ipa-status-left {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
  }
  .ipa-status-ok {
    background: var(--ipa-green-soft);
    color: #6EE7B7;
    border-color: rgba(16, 185, 129, 0.30);
  }
  .ipa-status-err {
    background: var(--ipa-red-soft);
    color: #FCA5A5;
    border-color: rgba(239, 68, 68, 0.32);
  }
  .ipa-status-port {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    opacity: 0.82;
  }
  .ipa-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
  }
  .ipa-dot-ok {
    background: var(--ipa-green);
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.25);
  }
  .ipa-dot-err {
    background: var(--ipa-red);
    box-shadow: 0 0 0 3px rgba(239, 68, 68, 0.25);
  }

  /* Sidebar section headings */
  .ipa-side-label {
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #7C8DB5;
    margin: 0.95rem 0 0.4rem 0;
  }

  /* Sidebar uploader dropzone */
  [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: var(--ipa-navy-2);
    border: 1px dashed #33456E;
    border-radius: 12px;
    padding: 0.85rem 0.65rem;
    transition: border-color 0.2s ease, background 0.2s ease;
  }
  [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--ipa-indigo);
    background: rgba(99, 102, 241, 0.08);
  }

  /* Primary gradient buttons */
  .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #3B82F6 100%) !important;
    border: 1px solid rgba(129, 140, 248, 0.45) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.26);
    transition: transform 0.15s ease, box-shadow 0.2s ease, opacity 0.15s ease;
  }
  .stButton > button[kind="primary"]:hover:not(:disabled) {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.40);
  }
  .stButton > button[kind="secondary"] {
    background: var(--ipa-navy) !important;
    border: 1px solid var(--ipa-border) !important;
    transition: border-color 0.15s ease, background 0.15s ease, transform 0.15s ease;
  }
  .stButton > button[kind="secondary"]:hover:not(:disabled) {
    border-color: var(--ipa-indigo) !important;
    background: var(--ipa-indigo-soft) !important;
    transform: translateY(-1px);
  }

  /* Sidebar indexed policy cards */
  .ipa-policy-card {
    background: linear-gradient(135deg, #121A30 0%, #0F1629 100%);
    border: 1px solid var(--ipa-border);
    border-radius: 11px;
    padding: 0.65rem 0.78rem;
    margin-bottom: 0.35rem;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.22);
    transition: border-color 0.18s ease, transform 0.18s ease;
  }
  .ipa-policy-card:hover {
    border-color: var(--ipa-border-hover);
    transform: translateY(-1px);
  }
  .ipa-policy-name {
    font-size: 0.86rem;
    font-weight: 600;
    color: #FFFFFF;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .ipa-policy-file {
    font-size: 0.71rem;
    color: var(--ipa-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    margin-top: 2px;
  }
  .ipa-policy-meta {
    display: flex;
    gap: 0.38rem;
    flex-wrap: wrap;
    margin-top: 0.4rem;
  }
  .ipa-chip {
    display: inline-block;
    font-size: 0.69rem;
    font-weight: 500;
    color: #CBD5E1;
    background: rgba(148, 163, 184, 0.11);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 6px;
    padding: 0.12rem 0.44rem;
  }
  .ipa-chip-accent {
    color: #C7D2FE;
    background: var(--ipa-indigo-soft);
    border-color: rgba(99, 102, 241, 0.32);
  }
  .ipa-chip-blue {
    color: #BFDBFE;
    background: var(--ipa-blue-soft);
    border-color: rgba(59, 130, 246, 0.32);
  }

  /* Hero dashboard card */
  .ipa-hero {
    background:
      radial-gradient(circle at 92% 18%, rgba(99, 102, 241, 0.24), transparent 46%),
      radial-gradient(circle at 75% 90%, rgba(59, 130, 246, 0.14), transparent 44%),
      linear-gradient(135deg, #0F1629 0%, #0B1222 100%);
    border: 1px solid var(--ipa-border-hover);
    border-radius: 16px;
    padding: 1.45rem 1.65rem;
    margin: 0.2rem 0 0.95rem 0;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.32);
  }
  .ipa-hero-kicker {
    display: inline-block;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #A5B4FC;
    background: rgba(99, 102, 241, 0.16);
    border: 1px solid rgba(129, 140, 248, 0.28);
    border-radius: 999px;
    padding: 0.18rem 0.65rem;
    margin-bottom: 0.55rem;
  }
  .ipa-hero h1 {
    margin: 0;
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(90deg, #FFFFFF 0%, #CBD5E1 65%, #A5B4FC 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    line-height: 1.2;
  }
  .ipa-hero p {
    margin: 0.38rem 0 0 0;
    font-size: 0.96rem;
    color: var(--ipa-muted);
    max-width: 720px;
  }

  /* Dashboard KPI metric cards */
  [data-testid="stMetric"] {
    background: linear-gradient(145deg, #111930 0%, #0D1426 100%);
    border: 1px solid var(--ipa-border);
    border-radius: 13px;
    padding: 0.9rem 1.05rem;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.24);
    transition: border-color 0.2s ease, transform 0.2s ease;
  }
  [data-testid="stMetric"]:hover {
    border-color: var(--ipa-border-hover);
    transform: translateY(-2px);
  }
  [data-testid="stMetricLabel"] {
    color: #8EA0C2 !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
  }
  [data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 1.55rem !important;
    font-weight: 700 !important;
  }

  /* Tabs polish */
  [data-testid="stTabs"] [role="tablist"] {
    gap: 0.5rem;
    border-bottom: 1px solid var(--ipa-border);
    margin-bottom: 0.35rem;
  }
  [data-testid="stTabs"] button[role="tab"] {
    padding: 0.6rem 1rem;
    font-weight: 600;
    font-size: 0.91rem;
    color: var(--ipa-muted);
    border-radius: 8px 8px 0 0;
    transition: color 0.15s ease, background 0.15s ease;
  }
  [data-testid="stTabs"] button[role="tab"]:hover {
    color: #FFFFFF;
    background: rgba(99, 102, 241, 0.08);
  }
  [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #FFFFFF;
  }

  /* Chat message bubbles */
  [data-testid="stChatMessage"] {
    background: var(--ipa-navy);
    border: 1px solid var(--ipa-border);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    line-height: 1.62;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
  }
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.18) 0%, rgba(59, 130, 246, 0.11) 100%);
    border-color: rgba(99, 102, 241, 0.35);
  }

  /* Chat input area */
  [data-testid="stChatInput"] {
    border-radius: 14px !important;
    border: 1px solid var(--ipa-border-hover) !important;
    background: var(--ipa-navy) !important;
    box-shadow: 0 6px 22px rgba(0, 0, 0, 0.28);
  }
  [data-testid="stChatInput"]:focus-within {
    border-color: var(--ipa-indigo) !important;
    box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.22), 0 6px 22px rgba(0, 0, 0, 0.28);
  }

  /* Styled fintech table for coverage summaries */
  .ipa-table-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid var(--ipa-border-hover);
    border-radius: 12px;
    background: #0B1221;
    margin: 0.7rem 0 0.9rem 0;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.20);
  }
  .ipa-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
    line-height: 1.58;
    min-width: 480px;
  }
  .ipa-table thead th {
    background: #141E36;
    color: #E2E8F0;
    font-weight: 700;
    font-size: 0.75rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    text-align: left;
    padding: 0.76rem 1rem;
    border-bottom: 1px solid var(--ipa-border-hover);
    white-space: nowrap;
  }
  .ipa-table tbody td {
    padding: 0.78rem 1rem;
    border-bottom: 1px solid rgba(30, 42, 69, 0.85);
    color: #E5E7EB;
    vertical-align: top;
    word-break: break-word;
  }
  .ipa-table tbody tr:last-child td {
    border-bottom: none;
  }
  .ipa-table tbody tr {
    transition: background 0.14s ease;
  }
  .ipa-table tbody tr:hover td {
    background: rgba(99, 102, 241, 0.07);
  }
  .ipa-table tbody td:first-child {
    font-weight: 600;
    color: #F8FAFC;
    min-width: 150px;
    width: 22%;
  }
  .ipa-table tbody td:last-child {
    min-width: 135px;
  }
  .ipa-val-hl {
    color: #C7D2FE;
    font-weight: 600;
    background: rgba(99, 102, 241, 0.18);
    border: 1px solid rgba(129, 140, 248, 0.25);
    border-radius: 6px;
    padding: 0.05rem 0.36rem;
    white-space: nowrap;
  }
  .ipa-cite-tag {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    color: #93C5FD;
    background: rgba(59, 130, 246, 0.13);
    border: 1px solid rgba(59, 130, 246, 0.28);
    border-radius: 6px;
    padding: 0.06rem 0.38rem;
    margin: 0.1rem 0;
  }

  /* Empty state card */
  .ipa-empty {
    background: linear-gradient(145deg, #0F1629 0%, #0C1222 100%);
    border: 1px dashed var(--ipa-border-hover);
    border-radius: 14px;
    padding: 1.75rem 1.35rem;
    text-align: center;
    margin: 0.75rem 0 1rem 0;
  }
  .ipa-empty-title {
    font-size: 1.02rem;
    font-weight: 600;
    color: #FFFFFF;
    margin-bottom: 0.28rem;
  }
  .ipa-empty-sub {
    font-size: 0.87rem;
    color: var(--ipa-muted);
    max-width: 560px;
    margin: 0 auto;
  }

  /* Compare card headers */
  .ipa-cmp-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    padding-bottom: 0.6rem;
    margin-bottom: 0.7rem;
    border-bottom: 1px solid var(--ipa-border-hover);
  }
  .ipa-cmp-title {
    font-size: 1.06rem;
    font-weight: 700;
    color: #FFFFFF;
    word-break: break-word;
  }

  /* Citation quote card */
  .ipa-source-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
    margin-bottom: 0.35rem;
  }
  .ipa-source-quote {
    background: #080D18;
    border-left: 3px solid var(--ipa-indigo);
    border-radius: 0 9px 9px 0;
    padding: 0.7rem 0.9rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.79rem;
    line-height: 1.58;
    color: #CBD5E1;
    white-space: pre-wrap;
    word-break: break-word;
    margin-bottom: 0.78rem;
  }

  /* Responsive adjustments */
  @media (max-width: 900px) {
    .ipa-hero { padding: 1.1rem 1.2rem; }
    .ipa-hero h1 { font-size: 1.45rem; }
  }
  @media (max-width: 640px) {
    .ipa-hero h1 { font-size: 1.25rem; }
    .ipa-table { font-size: 0.82rem; }
    .ipa-table thead th, .ipa-table tbody td { padding: 0.58rem 0.65rem; }
    [data-testid="stChatMessage"] { padding: 0.78rem 0.9rem; }
  }
</style>
"""

# Sanitizer-proof brand mark (pure CSS checkmark inside gradient tile)
BRAND_ICON_HTML = '<div class="ipa-brand-check"></div>'

# ----------------------------------------------------------------------------
# Session state initialization
# ----------------------------------------------------------------------------
if "api_url" not in st.session_state:
    st.session_state.api_url = api_client.DEFAULT_API_URL
if "qa_history" not in st.session_state:
    # Separate conversation history per policy_id so chats never mix
    st.session_state.qa_history = {}
if "last_comparison" not in st.session_state:
    st.session_state.last_comparison = None
if "retrieval_mode" not in st.session_state:
    st.session_state.retrieval_mode = "hybrid"


# ----------------------------------------------------------------------------
# Safe Markdown / table formatting helpers (frontend only — zero prompt changes)
# ----------------------------------------------------------------------------
_BR_RE = re.compile(r"&lt;br\s*/?&gt;|<br\s*/?>", re.IGNORECASE)
_MONEY_RE = re.compile(
    r"(\b(?:USD|EUR|GBP|INR|\$)\s?[\d,]+(?:\.\d+)?\b|\b\d+(?:\.\d+)?\s?%|\b\d+\s+(?:months?|days?|hours?|business days?|years?)\b)",
    re.IGNORECASE,
)
_FULLWIDTH_BRACKET_RE = re.compile(r"【([^】]+)】")
_CITE_INLINE_RE = re.compile(r"(\[[^\]]*p\.\d+[^\]]*\])", re.IGNORECASE)


def _norm_brackets(text: str) -> str:
    return _FULLWIDTH_BRACKET_RE.sub(r"[\1]", text)


def _format_cell_html(raw: str) -> str:
    """Escape cell text for XSS safety, restore <br> line breaks, and highlight key values."""
    text = _norm_brackets(raw.strip())
    escaped = html.escape(text)
    escaped = _BR_RE.sub("<br>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = _MONEY_RE.sub(r'<span class="ipa-val-hl">\1</span>', escaped)
    escaped = _CITE_INLINE_RE.sub(r'<span class="ipa-cite-tag">\1</span>', escaped)
    return escaped


def _is_table_sep(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    cells = [c.strip() for c in s.strip("|").split("|")]
    return bool(cells) and all(re.match(r"^:?-{2,}:?$", c) for c in cells)


def _split_table_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _render_table_html(header: list[str], rows: list[list[str]]) -> str:
    ths = "".join(f"<th>{html.escape(_norm_brackets(h))}</th>" for h in header)
    body_rows = []
    for row in rows:
        padded = row + [""] * max(0, len(header) - len(row))
        tds = "".join(f"<td>{_format_cell_html(cell)}</td>" for cell in padded[:len(header)])
        body_rows.append(f"<tr>{tds}</tr>")
    return (
        '<div class="ipa-table-wrap"><table class="ipa-table">'
        f"<thead><tr>{ths}</tr></thead><tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def render_formatted_answer(answer_text: str):
    """Render AI markdown cleanly: real line breaks for <br>, polished fintech tables, safe HTML."""
    normalized = _norm_brackets(answer_text or "")
    lines = normalized.splitlines()
    i = 0
    prose_buf: list[str] = []

    def flush_prose():
        if not prose_buf:
            return
        chunk = "\n".join(prose_buf).strip()
        prose_buf.clear()
        if chunk:
            chunk = re.sub(r"<br\s*/?>", "  \n", chunk, flags=re.IGNORECASE)
            st.markdown(chunk)

    while i < len(lines):
        if "|" in lines[i] and i + 1 < len(lines) and _is_table_sep(lines[i + 1]):
            flush_prose()
            header = _split_table_row(lines[i])
            i += 2
            rows = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_split_table_row(lines[i]))
                i += 1
            st.html(_render_table_html(header, rows))
        else:
            prose_buf.append(lines[i])
            i += 1
    flush_prose()


# ----------------------------------------------------------------------------
# Backend data & rendering helpers
# ----------------------------------------------------------------------------
@st.cache_data(ttl=15, show_spinner=False)
def _cached_health(api_url: str) -> dict:
    """Cache /health briefly so typing/widget reruns stay snappy."""
    return api_client.health(base_url=api_url)


def fetch_backend_state():
    """Fetch backend health and indexed policies list."""
    api_url = st.session_state.api_url
    try:
        info = _cached_health(api_url)
        items = api_client.list_policies(base_url=api_url)
        return info, items, None
    except api_client.BackendError as exc:
        _cached_health.clear()
        return None, [], str(exc)


def queue_question(text: str):
    """Callback for quick-question suggestion buttons."""
    st.session_state["pending_question"] = text


def render_citations(sources: list[dict], heading: str = "Source citations & exact clauses"):
    """Display policy name, page number, optional clause number, and verbatim excerpt."""
    if not sources:
        return
    with st.expander(f"{heading} ({len(sources)})", icon=":material/menu_book:", expanded=False):
        for s in sources:
            clause_chip = (
                f'<span class="ipa-chip ipa-chip-accent">{html.escape(str(s["clause"]))}</span>'
                if s.get("clause")
                else ""
            )
            meta_html = (
                '<div class="ipa-source-meta">'
                f'<span class="ipa-chip ipa-chip-blue">{html.escape(str(s["policy_name"]))}</span>'
                f'<span class="ipa-chip">Page {int(s["page"])} ({html.escape(str(s["loc"]))})</span>'
                f"{clause_chip}"
                "</div>"
                f'<div class="ipa-source-quote">{html.escape(str(s["text"]))}</div>'
            )
            st.html(meta_html)


def render_policy_answer(result: dict, card_badge: str | None = None):
    """Render an answer returned by /ask or /compare with citations and status handling."""
    if card_badge:
        chip_cls = "ipa-chip-blue" if card_badge == "Policy A" else "ipa-chip-accent"
        st.html(
            '<div class="ipa-cmp-head">'
            f'<div class="ipa-cmp-title">{html.escape(str(result["policy_name"]))}</div>'
            f'<span class="ipa-chip {chip_cls}">{html.escape(card_badge)}</span>'
            "</div>"
        )
    if result.get("failed"):
        st.error(result["answer"], title="Request failed", icon=":material/error:")
        return
    if result.get("not_found"):
        st.warning("Not found in this policy.", icon=":material/search_off:")
        return
    render_formatted_answer(result["answer"])
    render_citations(result.get("sources") or [])


def _comparison_overview_df(comp: dict) -> pd.DataFrame:
    """Build a structured factual summary table strictly from returned API citations."""
    records = []
    for label, key in (("Policy A", "policy_a"), ("Policy B", "policy_b")):
        res = comp[key]
        sources = res.get("sources") or []
        if res.get("failed"):
            status = "Error"
        elif res.get("not_found"):
            status = "Not found in policy"
        else:
            status = "Found in policy"
        pages = sorted({f"p.{s['page']}" for s in sources})
        clauses = []
        for s in sources:
            if s.get("clause") and s["clause"] not in clauses:
                clauses.append(s["clause"])
        records.append({
            "Slot": label,
            "Policy Name": res["policy_name"],
            "Topic Status": status,
            "Pages Cited": ", ".join(pages) if pages else "—",
            "Clauses Cited": ", ".join(clauses) if clauses else "No clause numbers in PDF",
        })
    return pd.DataFrame(records)


# ----------------------------------------------------------------------------
# Inject CSS & fetch live backend state
# ----------------------------------------------------------------------------
st.html(CUSTOM_CSS)
health_info, policy_list, backend_error = fetch_backend_state()

if health_info and st.session_state.retrieval_mode not in RETRIEVAL_MODES:
    st.session_state.retrieval_mode = health_info.get("retrieval_mode", "hybrid")

total_policies = len(policy_list)
total_pages = sum(int(p.get("pages", 0)) for p in policy_list)
host_label = re.sub(r"^https?://", "", st.session_state.api_url).rstrip("/")

# ----------------------------------------------------------------------------
# Sidebar: brand, backend status, PDF upload, indexed policy cards, settings
# ----------------------------------------------------------------------------
with st.sidebar:
    st.html(
        f"""
        <div class="ipa-brand">
          <div class="ipa-brand-icon">{BRAND_ICON_HTML}</div>
          <div>
            <div class="ipa-brand-title">Insurance Policy Assistant</div>
            <div class="ipa-brand-sub">AI Policy Reader &amp; Comparator</div>
          </div>
        </div>
        """
    )

    if backend_error:
        st.html(
            '<div class="ipa-status ipa-status-err">'
            '<span class="ipa-status-left"><span class="ipa-dot ipa-dot-err"></span><span>Backend offline</span></span>'
            f'<span class="ipa-status-port">{html.escape(host_label)}</span></div>'
        )
        st.caption(backend_error)
    else:
        st.html(
            '<div class="ipa-status ipa-status-ok">'
            '<span class="ipa-status-left"><span class="ipa-dot ipa-dot-ok"></span><span>FastAPI connected</span></span>'
            f'<span class="ipa-status-port">{html.escape(host_label)}</span></div>'
        )

    st.html('<div class="ipa-side-label">Upload policy PDF</div>')
    uploaded_file = st.file_uploader(
        "Drag & drop or browse PDF",
        type=["pdf"],
        accept_multiple_files=False,
        key="policy_uploader",
        help="Text-based PDFs only. Empty, non-PDF, or scanned image PDFs are rejected.",
    )
    custom_name = st.text_input(
        "Policy display name (optional)",
        placeholder="e.g. Aurora Shield Basic",
        key="policy_display_name",
    )
    if st.button(
        "Upload and index",
        icon=":material/upload_file:",
        type="primary",
        width="stretch",
        key="upload_policy_btn",
        disabled=uploaded_file is None or bool(backend_error),
    ):
        with st.spinner(f"Validating & indexing {uploaded_file.name}…"):
            try:
                created = api_client.upload_policy(
                    filename=uploaded_file.name,
                    data=uploaded_file.getvalue(),
                    policy_name=custom_name,
                    base_url=st.session_state.api_url,
                )
                st.toast(f"Indexed {created['name']}", icon=":material/task_alt:")
                st.rerun()
            except api_client.BackendError as exc:
                st.error(str(exc), title="Upload rejected", icon=":material/error:")

    st.html(f'<div class="ipa-side-label">Indexed policies ({total_policies})</div>')
    if not policy_list:
        st.caption("No policies uploaded yet. Add a PDF above to get started.")
    for pol in policy_list:
        col_card, col_del = st.columns([5.2, 0.9], vertical_alignment="center", gap="small")
        col_card.html(
            '<div class="ipa-policy-card">'
            f'<div class="ipa-policy-name">{html.escape(str(pol["name"]))}</div>'
            f'<div class="ipa-policy-file">{html.escape(str(pol["filename"]))}</div>'
            '<div class="ipa-policy-meta">'
            f'<span class="ipa-chip ipa-chip-blue">{int(pol["pages"])} pages</span>'
            f'<span class="ipa-chip">{int(pol["chunks"])} chunks</span>'
            "</div></div>"
        )
        if col_del.button(
            "×",
            key=f"del_pol_{pol['id']}",
            help=f"Remove {pol['name']}",
            type="tertiary",
        ):
            try:
                api_client.delete_policy(pol["id"], base_url=st.session_state.api_url)
                st.session_state.qa_history.pop(pol["id"], None)
                st.toast(f"Removed {pol['name']}", icon=":material/delete:")
                st.rerun()
            except api_client.BackendError as exc:
                st.error(str(exc), icon=":material/error:")

    st.space("small")
    with st.expander("Settings", icon=":material/settings:", expanded=False):
        default_mode = health_info.get("retrieval_mode", "hybrid") if health_info else "hybrid"
        mode_index = RETRIEVAL_MODES.index(default_mode) if default_mode in RETRIEVAL_MODES else 1
        st.selectbox(
            "Retrieval mode",
            options=RETRIEVAL_MODES,
            index=mode_index,
            key="retrieval_mode",
            help="rerank = hybrid + cross-encoder; hybrid = vector + BM25; mmr = diverse; sim = vector only.",
        )
        if health_info:
            st.caption(f"LLM ({health_info['llm_provider']}): {', '.join(health_info['llm_models'])}")
            st.caption(f"Embeddings: {health_info['embed_id']}")
            if not health_info.get("rerank_available"):
                st.caption("sentence-transformers not installed; rerank falls back to hybrid.")
        st.text_input("Backend API URL", key="api_url")

    with st.expander("About", icon=":material/info:", expanded=False):
        st.markdown(
            "**Insurance Policy Assistant - RAG**  \n"
            "Adapted from an earlier PDF question-answering app (Notes Assistant). "
            "Each uploaded policy has its own isolated FAISS index so answers never mix."
        )

# ----------------------------------------------------------------------------
# Main Dashboard: hero header, KPI metric cards, disclaimer
# ----------------------------------------------------------------------------
st.html(
    """
    <div class="ipa-hero">
      <div class="ipa-hero-kicker">AI-Powered RAG Dashboard</div>
      <h1>Your Insurance, Simplified.</h1>
      <p>Understand, analyze and compare your insurance policies with AI.</p>
    </div>
    """
)

k1, k2, k3 = st.columns(3)
k1.metric("Total indexed policies", str(total_policies), border=True, height="stretch")
k2.metric("Total PDF pages", str(total_pages), border=True, height="stretch")
k3.metric(
    "Backend status",
    "Offline" if backend_error else "Online",
    border=True,
    height="stretch",
)

st.info(
    "Answers are for informational purposes only and are not legal or insurance advice. "
    "The insurer's official policy document is always final.",
    title="Informational only",
    icon=":material/gavel:",
)

tab_ask, tab_compare = st.tabs(
    [":material/chat: Ask a policy", ":material/compare_arrows: Compare two policies"]
)

policy_by_id = {p["id"]: p for p in policy_list}
policy_ids = [p["id"] for p in policy_list]

# ----------------------------------------------------------------------------
# Tab 1: Ask a Policy (ChatGPT-style conversation interface)
# ----------------------------------------------------------------------------
with tab_ask:
    if not policy_list:
        st.html(
            """
            <div class="ipa-empty">
              <div class="ipa-empty-title">No policies indexed yet</div>
              <div class="ipa-empty-sub">Upload an insurance policy PDF in the sidebar to ask about coverage, exclusions, waiting periods, or claim conditions.</div>
            </div>
            """
        )
    else:
        with st.container(border=False):
            col_sel, col_clear = st.columns([5, 1.25], vertical_alignment="bottom")
            selected_id = col_sel.selectbox(
                "Active policy",
                options=policy_ids,
                format_func=lambda pid: f"{policy_by_id[pid]['name']}  ·  {policy_by_id[pid]['filename']}",
                key="ask_policy_id",
            )
            history = st.session_state.qa_history.setdefault(selected_id, [])
            if col_clear.button(
                "Clear chat",
                icon=":material/delete_sweep:",
                key="clear_chat_btn",
                width="stretch",
                disabled=not history,
            ):
                st.session_state.qa_history[selected_id] = []
                st.rerun()

            with st.container(horizontal=True):
                for label, icon, prompt_text in ASK_QUICK_TOPICS:
                    st.button(
                        label,
                        icon=icon,
                        key=f"quick_{label.lower().replace(' ', '_')}",
                        on_click=queue_question,
                        args=(prompt_text,),
                        disabled=bool(backend_error),
                        width="content",
                    )

        if not history:
            sel_meta = policy_by_id[selected_id]
            st.html(
                '<div class="ipa-empty">'
                f'<div class="ipa-empty-title">Ready to answer questions about {html.escape(sel_meta["name"])}</div>'
                f'<div class="ipa-empty-sub">{int(sel_meta["pages"])} pages indexed in an isolated vector store. '
                'Select a quick question above or type your own below.</div></div>'
            )

        for msg in history:
            if msg["role"] == "user":
                with st.chat_message("user", avatar=":material/person:"):
                    st.markdown(html.escape(msg["content"]).replace("\n", "  \n"))
            else:
                with st.chat_message("assistant", avatar=":material/shield:"):
                    render_policy_answer(msg["result"])

        typed_q = st.chat_input(
            "Ask about coverage, exclusions, waiting periods, or claim conditions…",
            key="policy_question_input",
            disabled=bool(backend_error),
        )
        question = (typed_q or "").strip() or st.session_state.pop("pending_question", "").strip()

        if question and selected_id:
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(html.escape(question).replace("\n", "  \n"))
            history_payload = [
                {
                    "role": m["role"],
                    "content": m["content"] if m["role"] == "user" else m["result"]["answer"],
                }
                for m in history
            ]
            history.append({"role": "user", "content": question})

            with st.chat_message("assistant", avatar=":material/shield:"):
                with st.spinner(f"Analyzing {policy_by_id[selected_id]['name']}…"):
                    try:
                        res = api_client.ask_policy(
                            policy_id=selected_id,
                            question=question,
                            mode=st.session_state.retrieval_mode,
                            history=history_payload,
                            base_url=st.session_state.api_url,
                        )
                    except api_client.BackendError as exc:
                        res = {
                            "policy_id": selected_id,
                            "policy_name": policy_by_id[selected_id]["name"],
                            "answer": str(exc),
                            "not_found": False,
                            "failed": True,
                            "sources": [],
                        }
                render_policy_answer(res)
            history.append({"role": "assistant", "result": res})

# ----------------------------------------------------------------------------
# Tab 2: Compare Two Policies
# ----------------------------------------------------------------------------
with tab_compare:
    if len(policy_list) < 2:
        st.html(
            """
            <div class="ipa-empty">
              <div class="ipa-empty-title">Upload at least two policies to compare</div>
              <div class="ipa-empty-sub">Each policy is queried independently so findings and citations never mix.</div>
            </div>
            """
        )
    else:
        with st.container(border=True):
            c1, c2 = st.columns(2)
            pol_a_id = c1.selectbox(
                "Policy A",
                options=policy_ids,
                index=0,
                format_func=lambda pid: f"{policy_by_id[pid]['name']} ({policy_by_id[pid]['filename']})",
                key="compare_policy_a",
            )
            pol_b_id = c2.selectbox(
                "Policy B",
                options=policy_ids,
                index=1,
                format_func=lambda pid: f"{policy_by_id[pid]['name']} ({policy_by_id[pid]['filename']})",
                key="compare_policy_b",
            )

            topic_choice = st.segmented_control(
                "Comparison topic",
                options=COMPARE_TOPICS,
                default="Waiting periods",
                key="compare_topic_choice",
            )
            if topic_choice == "Custom":
                topic = st.text_input(
                    "Custom comparison topic",
                    placeholder="e.g. ambulance coverage, room rent limit, maternity benefit",
                    key="compare_custom_topic",
                )
            else:
                topic = topic_choice or "Waiting periods"

            if st.button(
                "Compare policies",
                icon=":material/compare_arrows:",
                type="primary",
                key="compare_btn",
                disabled=bool(backend_error),
            ):
                if pol_a_id == pol_b_id:
                    st.error("Please choose two different policies to compare.", icon=":material/error:")
                elif not topic.strip():
                    st.error("Please enter a comparison topic.", icon=":material/error:")
                else:
                    with st.spinner(f"Comparing both policies on '{topic}'…"):
                        try:
                            st.session_state.last_comparison = api_client.compare_policies(
                                policy_a_id=pol_a_id,
                                policy_b_id=pol_b_id,
                                topic=topic.strip(),
                                mode=st.session_state.retrieval_mode,
                                base_url=st.session_state.api_url,
                            )
                        except api_client.BackendError as exc:
                            st.error(str(exc), title="Comparison failed", icon=":material/error:")

        comp = st.session_state.last_comparison
        if comp:
            st.markdown(f"#### Comparison results: **{comp['topic']}**")
            st.dataframe(
                _comparison_overview_df(comp),
                hide_index=True,
                width="stretch",
                alt="Comparison citation overview table",
            )

            col_a, col_b = st.columns(2, border=True)
            with col_a:
                render_policy_answer(comp["policy_a"], card_badge="Policy A")
            with col_b:
                render_policy_answer(comp["policy_b"], card_badge="Policy B")
