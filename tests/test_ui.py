"""Streamlit UI smoke tests using AppTest with mocked API client calls."""
from streamlit.testing.v1 import AppTest

import api_client
from tests.conftest import ROOT

SAMPLE_POLICIES = [
    {
        "id": "p1", "name": "Aurora Shield Basic", "filename": "aurora.pdf",
        "pages": 3, "chunks": 4, "created": "2026-12-03", "sha256": "hash_aurora",
    },
    {
        "id": "p2", "name": "Horizon Care Plus", "filename": "horizon.pdf",
        "pages": 3, "chunks": 4, "created": "2026-12-02", "sha256": "hash_horizon",
    },
    # Intentional duplicate SHA-256 entry simulating stale backend response
    {
        "id": "p2_dup", "name": "second", "filename": "horizon.pdf",
        "pages": 3, "chunks": 4, "created": "2026-12-01", "sha256": "hash_horizon",
    },
]


def _mock_backend(monkeypatch):
    monkeypatch.setattr(
        api_client,
        "health",
        lambda base_url=None: {
            "status": "ok",
            "llm_provider": "groq",
            "llm_models": ["m1"],
            "embed_provider": "local",
            "embed_id": "local:bge",
            "retrieval_mode": "hybrid",
            "rerank_available": False,
        },
    )
    monkeypatch.setattr(api_client, "list_policies", lambda base_url=None: SAMPLE_POLICIES)


def test_ui_disclaimer_ask_and_compare(monkeypatch):
    _mock_backend(monkeypatch)

    monkeypatch.setattr(
        api_client,
        "ask_policy",
        lambda policy_id, question, mode=None, history=None, base_url=None: {
            "policy_id": policy_id,
            "policy_name": "Aurora Shield Basic",
            "answer": (
                "Not found in this policy."
                if "mars" in question.lower()
                else (
                    "| Aspect | Details | Source |\n"
                    "| :--- | :--- | :--- |\n"
                    "| Deductible | USD 1,000<br><script>alert(1)</script> | Clause 1.1, 【Aurora Shield Basic p.1】 |"
                )
            ),
            "not_found": "mars" in question.lower(),
            "failed": False,
            "sources": []
            if "mars" in question.lower()
            else [
                {
                    "policy_name": "Aurora Shield Basic",
                    "file": "aurora.pdf",
                    "page": 1,
                    "loc": "p.1",
                    "clause": "Clause 1.1",
                    "clauses": ["Clause 1.1"],
                    "text": "Annual Deductible: USD 1,000",
                }
            ],
        },
    )

    monkeypatch.setattr(
        api_client,
        "compare_policies",
        lambda policy_a_id, policy_b_id, topic, mode=None, base_url=None: {
            "topic": topic,
            "policy_a": {
                "policy_id": policy_a_id,
                "policy_name": "Aurora Shield Basic",
                "answer": "Pre-existing waiting period: 36 months [Aurora Shield Basic p.3, Clause 3.2].",
                "not_found": False,
                "failed": False,
                "sources": [
                    {
                        "policy_name": "Aurora Shield Basic",
                        "file": "aurora.pdf",
                        "page": 3,
                        "loc": "p.3",
                        "clause": "Clause 3.2",
                        "clauses": ["Clause 3.2"],
                        "text": "Clause 3.2 Pre-Existing Conditions: 36 months.",
                    }
                ],
            },
            "policy_b": {
                "policy_id": policy_b_id,
                "policy_name": "Horizon Care Plus",
                "answer": "Pre-existing waiting period: 24 months [Horizon Care Plus p.3].",
                "not_found": False,
                "failed": False,
                "sources": [
                    {
                        "policy_name": "Horizon Care Plus",
                        "file": "horizon.pdf",
                        "page": 3,
                        "loc": "p.3",
                        "clause": None,
                        "clauses": [],
                        "text": "Pre-Existing Medical Conditions: 24 months.",
                    }
                ],
            },
        },
    )

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not at.exception
    # Dashboard KPI metrics and disclaimer
    metric_vals = [m.value for m in at.metric]
    assert "2" in metric_vals  # indexed policies
    assert "6" in metric_vals  # total pages
    assert "Online" in metric_vals
    assert any("official policy document is always final" in i.value for i in at.info)

    # Ask an answerable question with a Markdown table containing <br>, fullwidth brackets, and XSS probe
    at.chat_input(key="policy_question_input").set_value("What is the deductible?").run()
    assert not at.exception
    html_all = "\n".join(h.value for h in at.html)
    assert "USD 1,000" in html_all
    assert "<br>" in html_all
    assert "&lt;br&gt;" not in html_all
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_all
    assert "<script>alert(1)</script>" not in html_all
    assert "[Aurora Shield Basic p.1]" in html_all
    assert "Clause 1.1" in html_all

    # Ask an unanswerable question -> warning shows "Not found in this policy."
    at.chat_input(key="policy_question_input").set_value("Is travel to Mars covered?").run()
    assert not at.exception
    assert any("Not found in this policy." in w.value for w in at.warning)

    # Trigger side-by-side comparison
    at.button(key="compare_btn").click().run()
    assert not at.exception
    md_all = "\n".join(m.value for m in at.markdown)
    html_all = "\n".join(h.value for h in at.html)
    assert "36 months" in md_all
    assert "24 months" in md_all
    assert "Clause 3.2" in html_all
    assert len(at.dataframe) == 1
    assert "No clause numbers in PDF" in at.dataframe[0].value["Clauses Cited"].tolist()

    # Duplicate p2_dup must NOT appear in sidebar card list or count
    assert "Indexed policies (2)" in html_all
    assert "p2_dup" not in [b.key for b in at.button]
    assert at.button(key="clear_chat_btn").label == "Clear chat"

    # Two-step delete confirmation: clicking × shows Confirm / Cancel before deleting
    at.button(key="del_pol_p1").click().run()
    assert not at.exception
    assert at.session_state["confirm_delete_id"] == "p1"
    assert at.button(key="confirm_del_p1")
    at.button(key="cancel_del_p1").click().run()
    assert not at.exception
    assert at.session_state["confirm_delete_id"] is None
