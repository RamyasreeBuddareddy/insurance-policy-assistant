"""FastAPI backend tests using TestClient and mocked AI calls."""
from pathlib import Path

from fastapi.testclient import TestClient

import api
import RAG
from tests.conftest import FakeLLM, make_blank_pdf

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"
SAMPLE_A = SAMPLE_DIR / "sample_policy_a_aurora_shield.pdf"
SAMPLE_B = SAMPLE_DIR / "sample_policy_b_horizon_care.pdf"

client = TestClient(api.app)


def test_root_docs_openapi_and_cors():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json() == {
        "message": "API is running successfully",
        "status": "success",
    }

    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "Swagger UI" in docs.text

    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    paths = schema.json()["paths"]
    for route in ("/", "/health", "/policies", "/policies/upload", "/policies/{policy_id}", "/ask", "/compare"):
        assert route in paths

    # Preflight CORS check for local Streamlit origin
    pre = client.options(
        "/ask",
        headers={
            "Origin": "http://localhost:8501",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert pre.status_code == 200
    assert pre.headers.get("access-control-allow-origin") == "http://localhost:8501"


def test_health_and_empty_policy_list():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r2 = client.get("/policies")
    assert r2.status_code == 200
    assert r2.json() == []


def test_upload_rejects_invalid_empty_fake_and_scanned_files(tmp_path):
    # Non-PDF
    r = client.post(
        "/policies/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert r.status_code == 400
    assert "Only PDF" in r.json()["detail"]

    # Empty 0-byte PDF
    r = client.post(
        "/policies/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert r.status_code == 400
    assert "empty" in r.json()["detail"].lower()

    # Renamed non-PDF
    r = client.post(
        "/policies/upload",
        files={"file": ("fake.pdf", b"not really a pdf", "application/pdf")},
    )
    assert r.status_code == 400
    assert "missing PDF header" in r.json()["detail"]

    # Scanned/blank PDF (no extractable text)
    scanned = make_blank_pdf(tmp_path / "scanned.pdf")
    r = client.post(
        "/policies/upload",
        files={"file": ("scanned.pdf", scanned.read_bytes(), "application/pdf")},
    )
    assert r.status_code == 400
    assert "scanned" in r.json()["detail"].lower()

    # None of the rejected uploads should remain listed
    assert client.get("/policies").json() == []


def test_upload_ask_not_found_compare_and_delete_flow(monkeypatch):
    # Upload both fictional sample policies
    up_a = client.post(
        "/policies/upload",
        files={"file": (SAMPLE_A.name, SAMPLE_A.read_bytes(), "application/pdf")},
        data={"policy_name": "Aurora Shield Basic"},
    )
    assert up_a.status_code == 201
    pol_a = up_a.json()
    assert pol_a["name"] == "Aurora Shield Basic"
    assert pol_a["pages"] == 3

    up_b = client.post(
        "/policies/upload",
        files={"file": (SAMPLE_B.name, SAMPLE_B.read_bytes(), "application/pdf")},
        data={"policy_name": "Horizon Care Plus"},
    )
    assert up_b.status_code == 201
    pol_b = up_b.json()

    # Re-uploading identical PDF bytes returns HTTP 200 with existing policy (no duplicate card/index)
    dup_b = client.post(
        "/policies/upload",
        files={"file": (SAMPLE_B.name, SAMPLE_B.read_bytes(), "application/pdf")},
        data={"policy_name": "second"},
    )
    assert dup_b.status_code == 200
    assert dup_b.json()["id"] == pol_b["id"]
    assert dup_b.json()["already_indexed"] is True
    assert len(client.get("/policies").json()) == 2

    # Mock LLM responses
    def fake_llm(prompt, **kwargs):
        if "space tourism" in prompt.lower():
            return "Not found in this policy."
        if "Aurora Shield Basic" in prompt:
            return "Waiting period is 36 months for pre-existing conditions [Aurora Shield Basic p.3, Clause 3.2]."
        return "Waiting period is 24 months for pre-existing conditions [Horizon Care Plus p.3]."

    monkeypatch.setattr(RAG, "get_llm", lambda name: FakeLLM(fake_llm))

    # Ask Policy A -> citation includes clause number
    ask_a = client.post(
        "/ask",
        json={"policy_id": pol_a["id"], "question": "What is the pre-existing waiting period?", "mode": "hybrid"},
    )
    assert ask_a.status_code == 200
    body_a = ask_a.json()
    assert body_a["not_found"] is False
    assert body_a["sources"][0]["policy_name"] == "Aurora Shield Basic"
    assert body_a["sources"][0]["page"] == 3
    assert "Clause 3.2" in (body_a["sources"][0]["clause"] or "")
    assert "insurer" in body_a["disclaimer"].lower()

    # Ask unanswerable -> Not found in this policy., empty sources
    nf = client.post(
        "/ask",
        json={"policy_id": pol_a["id"], "question": "Does this cover space tourism?", "mode": "hybrid"},
    )
    assert nf.status_code == 200
    assert nf.json()["not_found"] is True
    assert nf.json()["answer"] == "Not found in this policy."
    assert nf.json()["sources"] == []

    # Compare rejects identical policy IDs
    bad_cmp = client.post(
        "/compare",
        json={"policy_a_id": pol_a["id"], "policy_b_id": pol_a["id"], "topic": "waiting periods"},
    )
    assert bad_cmp.status_code == 400

    # Compare A vs B -> separate citations; B has no clause number
    cmp_res = client.post(
        "/compare",
        json={
            "policy_a_id": pol_a["id"],
            "policy_b_id": pol_b["id"],
            "topic": "waiting periods",
            "mode": "hybrid",
        },
    )
    assert cmp_res.status_code == 200
    cbody = cmp_res.json()
    assert cbody["policy_a"]["policy_name"] == "Aurora Shield Basic"
    assert cbody["policy_b"]["policy_name"] == "Horizon Care Plus"
    assert cbody["policy_a"]["has_clause_numbers"] is True
    assert cbody["policy_b"]["has_clause_numbers"] is False
    assert cbody["policy_a"]["sources"][0]["clause"] is not None
    assert cbody["policy_b"]["sources"][0]["clause"] is None

    # Delete Policy A -> subsequent /ask returns 404
    d = client.delete(f"/policies/{pol_a['id']}")
    assert d.status_code == 200
    missing = client.post("/ask", json={"policy_id": pol_a["id"], "question": "Coverage?"})
    assert missing.status_code == 404
