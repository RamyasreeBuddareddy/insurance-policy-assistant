"""Evaluate retrieval against a user-provided CSV of questions and expected pages.

No questions or results are hardcoded. You supply the CSV file.

CSV format (header required):
    policy_name,question,expected_page

Where:
    policy_name   - path to a PDF file (absolute or relative to --pdf-dir), OR
                    the display name/filename of a policy already indexed in `data/policies.json`
                    (can be omitted if you pass --pdf <path> on the command line)
    question      - the test question to run against that policy's index
    expected_page - 1-based page number expected to appear in retrieved chunks
                    (you may also pass multiple pages separated by '|', e.g. '2|3')

Usage:
    python eval_retrieval.py --csv my_questions.csv
    python eval_retrieval.py --csv my_questions.csv --pdf sample_docs/sample_policy_a_aurora_shield.pdf
    python eval_retrieval.py --csv my_questions.csv --mode hybrid --k 5
"""
import argparse
import csv
import tempfile
from pathlib import Path

import policies as store
import RAG

KS = (1, 3, 5)


def parse_expected_pages(raw: str) -> set[int]:
    """Parse '2' or '2|3' into a set of 1-based page numbers."""
    pages = set()
    for part in str(raw).replace(",", "|").split("|"):
        part = part.strip()
        if part:
            pages.add(int(part))
    if not pages:
        raise ValueError(f"Invalid expected_page value: {raw!r}")
    return pages


def load_csv_rows(csv_path: Path) -> list[dict]:
    """Read evaluation questions from CSV. Raises ValueError if required columns are missing."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = set(reader.fieldnames or [])
        required = {"question", "expected_page"}
        if not required.issubset(fields):
            missing = sorted(required - fields)
            raise ValueError(f"CSV is missing required column(s): {', '.join(missing)}")

        rows = []
        for line_no, row in enumerate(reader, start=2):
            q = (row.get("question") or "").strip()
            exp_raw = (row.get("expected_page") or "").strip()
            pol = (row.get("policy_name") or "").strip()
            if not q and not exp_raw:
                continue  # skip blank lines
            if not q or not exp_raw:
                raise ValueError(f"Row {line_no} is incomplete (question and expected_page required).")
            rows.append({
                "policy_name": pol,
                "question": q,
                "expected_pages": parse_expected_pages(exp_raw),
            })
    return rows


def _resolve_kb(policy_ref: str, default_pdf: Path | None, pdf_dir: Path, kb_cache: dict,
                tmp_dir: Path, embeddings=None, embed_id: str | None = None) -> RAG.KnowledgeBase:
    """Resolve a CSV policy_name (or --pdf) to an isolated KnowledgeBase."""
    if default_pdf is not None:
        key = f"pdf:{default_pdf.resolve()}"
        if key not in kb_cache:
            kb = RAG.KnowledgeBase(tmp_dir / f"idx_{len(kb_cache)}", embeddings=embeddings, embed_id=embed_id)
            kb.add_file(default_pdf, policy_name=default_pdf.stem)
            kb_cache[key] = kb
        return kb_cache[key]

    if not policy_ref:
        raise ValueError("Row is missing policy_name and no --pdf argument was supplied.")

    # 1. Check if policy_ref is a direct PDF path (or inside pdf_dir)
    for candidate in (Path(policy_ref), pdf_dir / policy_ref):
        if candidate.exists() and candidate.suffix.lower() == ".pdf":
            key = f"pdf:{candidate.resolve()}"
            if key not in kb_cache:
                kb = RAG.KnowledgeBase(
                    tmp_dir / f"idx_{len(kb_cache)}", embeddings=embeddings, embed_id=embed_id
                )
                kb.add_file(candidate, policy_name=candidate.stem)
                kb_cache[key] = kb
            return kb_cache[key]

    # 2. Fall back to matching an already-indexed policy in policies.json
    for meta in store.load_all().values():
        if policy_ref.lower() in (meta["id"].lower(), meta["name"].lower(), meta["filename"].lower()):
            key = f"store:{meta['id']}"
            if key not in kb_cache:
                kb_cache[key] = RAG.KnowledgeBase(
                    store.index_path(meta["id"]), embeddings=embeddings, embed_id=embed_id
                )
            return kb_cache[key]

    raise FileNotFoundError(
        f"Could not find PDF or indexed policy matching '{policy_ref}'."
    )


def evaluate_rows(
    rows: list[dict],
    mode: str = "hybrid",
    top_k: int = 5,
    default_pdf: Path | None = None,
    pdf_dir: Path = Path("sample_docs"),
    embeddings=None,
    embed_id: str | None = None,
) -> dict:
    """Run retrieval evaluation on parsed CSV rows and return metrics + per-row details."""
    if not rows:
        return {"total": 0, "hit_at": {k: 0.0 for k in KS}, "mrr": 0.0, "details": []}

    kb_cache: dict[str, RAG.KnowledgeBase] = {}
    hits = {k: 0 for k in KS}
    rr_sum = 0.0
    details = []
    search_k = max(max(KS), top_k)

    with tempfile.TemporaryDirectory(prefix="policy_eval_") as tmp:
        tmp_dir = Path(tmp)
        for row in rows:
            kb = _resolve_kb(
                row["policy_name"],
                default_pdf=default_pdf,
                pdf_dir=pdf_dir,
                kb_cache=kb_cache,
                tmp_dir=tmp_dir,
                embeddings=embeddings,
                embed_id=embed_id,
            )
            docs = kb.searcher.search(row["question"], mode=mode, k=search_k)
            retrieved_pages = [RAG.page_number(d) for d in docs]

            first_rank = None
            for rank, pg in enumerate(retrieved_pages, start=1):
                if pg in row["expected_pages"]:
                    first_rank = rank
                    break

            for k in KS:
                if first_rank is not None and first_rank <= k:
                    hits[k] += 1
            rr_sum += (1.0 / first_rank) if first_rank else 0.0

            details.append({
                "policy_name": row["policy_name"] or (default_pdf.name if default_pdf else ""),
                "question": row["question"],
                "expected_pages": sorted(row["expected_pages"]),
                "retrieved_pages": retrieved_pages[:top_k],
                "first_rank": first_rank,
            })

    total = len(rows)
    return {
        "total": total,
        "mode": mode,
        "hit_at": {k: hits[k] / total for k in KS},
        "mrr": rr_sum / total,
        "details": details,
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate RAG retrieval using a CSV of questions and expected pages.")
    ap.add_argument("--csv", required=True, help="Path to CSV with columns: policy_name,question,expected_page")
    ap.add_argument("--pdf", default="", help="Optional single PDF to use for every row in the CSV")
    ap.add_argument("--pdf-dir", default="sample_docs", help="Folder searched for relative PDF names in CSV")
    ap.add_argument("--mode", default=RAG.DEFAULT_MODE, choices=RAG.MODES, help="Retrieval mode")
    ap.add_argument("--k", type=int, default=5, help="Number of retrieved pages to display per question")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(f"CSV file not found: {csv_path}")

    rows = load_csv_rows(csv_path)
    if not rows:
        print(
            f"No questions found in {csv_path}. "
            "Add rows with columns (policy_name,question,expected_page) and re-run."
        )
        return

    default_pdf = Path(args.pdf) if args.pdf else None
    result = evaluate_rows(
        rows,
        mode=args.mode,
        top_k=args.k,
        default_pdf=default_pdf,
        pdf_dir=Path(args.pdf_dir),
    )

    print(f"Mode: {result['mode']} | Questions evaluated: {result['total']}\n")
    for d in result["details"]:
        status = f"rank {d['first_rank']}" if d["first_rank"] else "MISS"
        print(
            f"[{status:<6}] expected={d['expected_pages']} got={d['retrieved_pages']} "
            f"| {d['policy_name']} | {d['question']}"
        )

    print("\nSummary:")
    for k in KS:
        print(f"  Hit@{k}: {result['hit_at'][k]:.2f}")
    print(f"  MRR  : {result['mrr']:.2f}")


if __name__ == "__main__":
    main()
