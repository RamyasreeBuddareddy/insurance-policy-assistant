"""Diagnostic CLI: inspect why a question returned 'Not found in this policy.'.

Usage (from the project folder):
    python scripts/diagnose.py "waiting period for pre-existing conditions"
    python scripts/diagnose.py "ambulance limit" --policy POLICY_ID
    python scripts/diagnose.py "ambulance limit" --ask
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import policies as store  # noqa: E402
import RAG  # noqa: E402

STOP = {
    "explain", "what", "how", "the", "and", "for", "are", "does", "about", "tell", "give",
    "with", "from", "this", "that", "was", "were", "who", "why", "when", "where", "which",
    "describe", "define", "show", "list", "please", "policy",
}


def pick_policy(policy_id: str) -> dict:
    all_pols = store.load_all()
    if policy_id:
        if policy_id not in all_pols:
            raise SystemExit(f"Policy '{policy_id}' not found in data/policies.json.")
        return all_pols[policy_id]
    recent = store.recent_first(all_pols)
    if not recent:
        raise SystemExit("No indexed policies found in data/policies.json.")
    return recent[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--policy", default="")
    ap.add_argument("--ask", action="store_true")
    args = ap.parse_args()

    meta = pick_policy(args.policy)
    kb = RAG.KnowledgeBase(store.index_path(meta["id"]))
    print(
        f"Engine: {RAG.VERSION} | provider: {RAG.LLM_PROVIDER} | models: {RAG.LLM_MODELS}\n"
        f"Policy: {meta['name']} ({meta['id']}) | file: {meta['filename']}"
    )
    if kb.stale:
        raise SystemExit("Index uses a different embedding model. Delete and re-upload the PDF.")

    s = kb.searcher
    print(f"Chunks: {len(s.docs)} | embeddings: {RAG.EMBED_ID} | mode: {RAG.DEFAULT_MODE}")

    words = [w for w in re.findall(r"[a-z0-9]+", args.question.lower()) if len(w) > 2 and w not in STOP]
    print(f"\n[1] Keyword presence in index: {words}")
    for w in words:
        n = sum(w in d.page_content.lower() for d in s.docs)
        print(f"   '{w}': {n} chunk(s)")

    print("\n[2] Retrieval rankings:")
    modes = [m for m in ("sim", "hybrid", "rerank") if m != "rerank" or RAG.rerank_available()]
    for mode in modes:
        docs = s.search(args.question, mode=mode, k=5)
        print(f"   {mode}:")
        for i, d in enumerate(docs, 1):
            clauses = RAG.extract_clause_numbers(d.page_content)
            cl = f" [{', '.join(clauses)}]" if clauses else ""
            preview = d.page_content[:90].replace("\n", " ")
            print(f"      {i}. {RAG.loc(d):<6}{cl} {preview!r}")

    if args.ask:
        print("\n[3] Model answer:")
        res = RAG.answer_policy(kb, meta["name"], args.question, mode=RAG.DEFAULT_MODE)
        print(res["answer"])
        for c in res["sources"]:
            cl = f" | {c['clause']}" if c["clause"] else ""
            print(f"   - {c['policy_name']} p.{c['page']}{cl}")


if __name__ == "__main__":
    main()
