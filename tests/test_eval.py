"""Tests for CSV-driven retrieval evaluation script (no invented results)."""
from pathlib import Path

import eval_retrieval
from tests.conftest import FakeEmbeddings

SAMPLE_A = Path(__file__).resolve().parent.parent / "sample_docs" / "sample_policy_a_aurora_shield.pdf"
TEMPLATE_CSV = Path(__file__).resolve().parent.parent / "sample_docs" / "eval_questions_template.csv"


def test_template_csv_has_header_and_no_invented_rows():
    rows = eval_retrieval.load_csv_rows(TEMPLATE_CSV)
    assert rows == []


def test_evaluate_rows_computes_hits_and_mrr(tmp_path):
    csv_file = tmp_path / "qs.csv"
    csv_file.write_text(
        "policy_name,question,expected_page\n"
        f"{SAMPLE_A.name},emergency ambulance limit,1\n"
        f"{SAMPLE_A.name},pre-existing conditions waiting period,3\n",
        encoding="utf-8",
    )
    rows = eval_retrieval.load_csv_rows(csv_file)
    assert len(rows) == 2

    res = eval_retrieval.evaluate_rows(
        rows,
        mode="hybrid",
        default_pdf=SAMPLE_A,
        embeddings=FakeEmbeddings(),
        embed_id="fake:bow",
    )
    assert res["total"] == 2
    assert res["hit_at"][5] == 1.0
    assert 0.0 < res["mrr"] <= 1.0
