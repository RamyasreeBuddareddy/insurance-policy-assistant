"""Unit tests for RAG.py: PDF validation, citations, clause numbers, not-found, and comparison."""
from pathlib import Path

import pytest

import RAG
from tests.conftest import FakeEmbeddings, FakeLLM, make_blank_pdf, make_text_pdf

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"
SAMPLE_A = SAMPLE_DIR / "sample_policy_a_aurora_shield.pdf"
SAMPLE_B = SAMPLE_DIR / "sample_policy_b_horizon_care.pdf"


def test_rejects_non_pdf_empty_fake_and_scanned_pdfs(tmp_path):
    # 1. Non-PDF extension
    txt = tmp_path / "notes.txt"
    txt.write_text("Not a PDF policy", encoding="utf-8")
    with pytest.raises(ValueError, match="Only PDF"):
        RAG.load_pdf(txt)

    # 2. Empty 0-byte PDF
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        RAG.load_pdf(empty)

    # 3. Renamed non-PDF file (missing %PDF- header)
    fake = tmp_path / "fake.pdf"
    fake.write_text("I am actually plain text", encoding="utf-8")
    with pytest.raises(ValueError, match="missing PDF header"):
        RAG.load_pdf(fake)

    # 4. Scanned / blank image-only PDF (valid PDF structure, no extractable text)
    scanned = make_blank_pdf(tmp_path / "scanned.pdf")
    with pytest.raises(ValueError, match="scanned"):
        RAG.load_pdf(scanned)

    # 5. Corrupted PDF bytes after header
    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"%PDF-1.4\nnot valid pdf objects at all")
    with pytest.raises(ValueError, match="Could not read PDF"):
        RAG.load_pdf(corrupt)


def test_extract_clause_numbers_only_when_present():
    with_clauses = (
        "Section 3: Waiting Periods\n"
        "Clause 3.2 Pre-Existing Conditions. Waiting period of 36 months.\n"
        "4.1 Notice Requirement. Inform within 48 hours."
    )
    assert RAG.extract_clause_numbers(with_clauses) == ["Section 3", "Clause 3.2", "4.1"]

    without_clauses = (
        "Waiting Periods\n"
        "Conditions diagnosed within 36 months before enrollment are covered after 24 months.\n"
        "Annual Limit: USD 250,000. Deductible: USD 500."
    )
    assert RAG.extract_clause_numbers(without_clauses) == []


def test_sample_fictional_policies_load_with_expected_clause_behavior():
    docs_a = RAG.load_pdf(SAMPLE_A, policy_name="Aurora Shield Basic")
    docs_b = RAG.load_pdf(SAMPLE_B, policy_name="Horizon Care Plus")

    assert len(docs_a) == 3
    assert len(docs_b) == 3

    sources_a = RAG.to_sources(docs_a, policy_name="Aurora Shield Basic")
    sources_b = RAG.to_sources(docs_b, policy_name="Horizon Care Plus")

    # Aurora Shield explicitly contains clause numbers
    assert any(s["clause"] and "Clause 3.2" in s["clause"] for s in sources_a)
    # Horizon Care intentionally has NO clause numbers -> clause must stay None
    assert all(s["clause"] is None for s in sources_b)


def test_answer_policy_citations_and_clause_omission(tmp_path, monkeypatch):
    kb_a = RAG.KnowledgeBase(tmp_path / "idx_a", embeddings=FakeEmbeddings(), embed_id="fake:bow", rate_limited=False)
    kb_a.add_file(SAMPLE_A, policy_name="Aurora Shield Basic")

    def fake_invoke_a(prompt, **kwargs):
        return "Pre-existing conditions have a 36-month waiting period [Aurora Shield Basic p.3, Clause 3.2]."

    monkeypatch.setattr(RAG, "get_llm", lambda name: FakeLLM(fake_invoke_a))
    res_a = RAG.answer_policy(kb_a, "Aurora Shield Basic", "What is the waiting period for pre-existing conditions?", mode="hybrid")

    assert res_a["not_found"] is False
    assert res_a["failed"] is False
    assert res_a["has_clause_numbers"] is True
    assert len(res_a["sources"]) >= 1
    src_a = res_a["sources"][0]
    assert src_a["policy_name"] == "Aurora Shield Basic"
    assert src_a["page"] == 3
    assert src_a["clause"] is not None
    assert "Clause 3.2" in src_a["clause"]
    assert "36 months" in src_a["text"]

    # Now test Policy B (no clause numbers in PDF -> clause must be None)
    kb_b = RAG.KnowledgeBase(tmp_path / "idx_b", embeddings=FakeEmbeddings(), embed_id="fake:bow", rate_limited=False)
    kb_b.add_file(SAMPLE_B, policy_name="Horizon Care Plus")

    def fake_invoke_b(prompt, **kwargs):
        return "Pre-existing conditions are covered after 24 months [Horizon Care Plus p.3]."

    monkeypatch.setattr(RAG, "get_llm", lambda name: FakeLLM(fake_invoke_b))
    res_b = RAG.answer_policy(kb_b, "Horizon Care Plus", "What is the waiting period for pre-existing conditions?", mode="hybrid")

    assert res_b["has_clause_numbers"] is False
    assert res_b["sources"][0]["policy_name"] == "Horizon Care Plus"
    assert res_b["sources"][0]["page"] == 3
    assert res_b["sources"][0]["clause"] is None
    assert "24 months" in res_b["sources"][0]["text"]


def test_answer_policy_not_found_returns_empty_sources(tmp_path, monkeypatch):
    kb = RAG.KnowledgeBase(tmp_path / "idx", embeddings=FakeEmbeddings(), embed_id="fake:bow", rate_limited=False)
    kb.add_file(SAMPLE_A, policy_name="Aurora Shield Basic")

    monkeypatch.setattr(RAG, "get_llm", lambda name: FakeLLM(lambda p, **kw: "Not found in this policy."))
    res = RAG.answer_policy(kb, "Aurora Shield Basic", "Does this cover space tourism?", mode="hybrid")

    assert res["not_found"] is True
    assert res["answer"] == "Not found in this policy."
    assert res["sources"] == []


def test_compare_policies_keeps_indexes_strictly_separate(tmp_path, monkeypatch):
    pdf_a = make_text_pdf(tmp_path / "a.pdf", ["Clause 1.1 Room limit is USD 350 per day for Aurora Alpha."])
    pdf_b = make_text_pdf(tmp_path / "b.pdf", ["Private rooms have no daily cap for Horizon Beta."])

    kb_a = RAG.KnowledgeBase(tmp_path / "idx_a", embeddings=FakeEmbeddings(), embed_id="fake:bow", rate_limited=False)
    kb_b = RAG.KnowledgeBase(tmp_path / "idx_b", embeddings=FakeEmbeddings(), embed_id="fake:bow", rate_limited=False)
    kb_a.add_file(pdf_a, policy_name="Aurora Alpha")
    kb_b.add_file(pdf_b, policy_name="Horizon Beta")

    prompts_seen = []

    def fake_compare_llm(prompt, **kwargs):
        prompts_seen.append(prompt)
        if "Aurora Alpha" in prompt:
            return "- Room limit USD 350/day [Aurora Alpha p.1, Clause 1.1]."
        return "- Private rooms have no daily cap [Horizon Beta p.1]."

    monkeypatch.setattr(RAG, "get_llm", lambda name: FakeLLM(fake_compare_llm))
    comp = RAG.compare_policies(kb_a, "Aurora Alpha", kb_b, "Horizon Beta", "room rent limit", mode="hybrid")

    # Verify Policy A prompt never received Policy B text and vice versa
    assert len(prompts_seen) == 2
    assert "Horizon Beta" not in prompts_seen[0]
    assert "no daily cap" not in prompts_seen[0]
    assert "Aurora Alpha" not in prompts_seen[1]
    assert "USD 350" not in prompts_seen[1]

    assert comp["policy_a"]["policy_name"] == "Aurora Alpha"
    assert comp["policy_a"]["sources"][0]["clause"] == "Clause 1.1"
    assert comp["policy_b"]["policy_name"] == "Horizon Beta"
    assert comp["policy_b"]["sources"][0]["clause"] is None


def test_cited_sources_page_boundary():
    from langchain_core.documents import Document

    d1 = Document(page_content="Page one", metadata={"source": "p.pdf", "page": 0, "label": "p.1"})
    d10 = Document(page_content="Page ten", metadata={"source": "p.pdf", "page": 9, "label": "p.10"})

    # Citing p.10 must NOT match p.1
    assert RAG.cited_sources("See [MyPolicy p.10]", [d1, d10], policy_name="MyPolicy") == [d10]


def test_call_llm_redacts_api_keys(monkeypatch):
    def fail(prompt, **kwargs):
        raise RuntimeError("401 Invalid key gsk_secret1234567890")

    monkeypatch.setattr(RAG, "get_llm", lambda name: FakeLLM(fail))
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1"])
    out = RAG.call_llm("hello")
    assert "gsk_secret1234567890" not in out
    assert "[REDACTED]" in out
