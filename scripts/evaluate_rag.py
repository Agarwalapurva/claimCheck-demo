"""Retrieval evaluation: does the search find the right policy clause? (No LLM tokens.)

Metrics on data/reference/policy_questions.yaml, per split:
  recall@k  share of questions with a correct clause in the top k results
  MRR       mean of 1 / rank of the first correct clause (0 if not in the top 10)
Tune on dev, report on held-out.

Usage:
  python scripts/build_clauses.py data/private/policies/<wording>.pdf   # once
  python scripts/evaluate_rag.py                 # BM25 only and hybrid, dev + held-out
  python scripts/evaluate_rag.py --no-embed      # BM25 only (no model download)
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claimcheck.clauses import load_clauses  # noqa: E402
from claimcheck.policy_search import ClauseSearcher  # noqa: E402
from scripts.build_clauses import DEFAULT_OUT  # noqa: E402

QUESTIONS = ROOT / "data" / "reference" / "policy_questions.yaml"


def score(searcher: ClauseSearcher, questions: list[dict]) -> dict:
    ks, rr, misses = {1: 0, 3: 0, 5: 0}, 0.0, []
    for q in questions:
        ids = [h.clause.id for h in searcher.search(q["q"], k=10)]
        rank = next((i + 1 for i, cid in enumerate(ids) if cid in q["gold"]), None)
        for k in ks:
            ks[k] += bool(rank and rank <= k)
        rr += 1 / rank if rank else 0.0
        if not rank or rank > 3:
            misses.append({"q": q["q"], "gold": q["gold"], "rank": rank, "top3": ids[:3]})
    n = len(questions)
    return {"questions": n, **{f"recall@{k}": v / n for k, v in ks.items()}, "mrr": rr / n, "misses": misses}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clauses", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--show-misses", action="store_true")
    ap.add_argument("--heldout", action="store_true",
                    help="also score held-out questions (only once, after choosing on dev)")
    args = ap.parse_args()
    if not args.clauses.exists():
        sys.exit(f"No parsed clauses at {args.clauses}. Run scripts/build_clauses.py first.")
    clauses = load_clauses(args.clauses)
    questions = yaml.safe_load(QUESTIONS.read_text())["questions"]
    known = {c.id for c in clauses}
    bad = [g for q in questions for g in q["gold"] if g not in known]
    if bad:
        sys.exit(f"Gold clause IDs not in the parsed wording: {bad}")

    # Tried on dev and dropped: title_weight=2 (R@1 0.647 -> 0.588), rerank_top=20 (same R@3,
    # MRR +0.002, twice the reranking work). Chosen on dev: hybrid + reranker over the top 10.
    configs = {"bm25": ClauseSearcher(clauses)}
    if not args.no_embed:
        from claimcheck.match import FastEmbedder
        from claimcheck.policy_search import FastReranker
        emb = FastEmbedder()
        configs["hybrid"] = ClauseSearcher(clauses, emb)
        configs["hybrid+rerank (chosen)"] = ClauseSearcher(clauses, emb, reranker=FastReranker())

    results = {}
    print(f"{len(clauses)} clauses, {len(questions)} questions\n")
    print(f"  {'config':21s} {'split':8s} {'n':>3s} {'R@1':>6s} {'R@3':>6s} {'R@5':>6s} {'MRR':>6s}")
    for name, searcher in configs.items():
        for split in (("dev", "heldout") if args.heldout else ("dev",)):
            r = score(searcher, [q for q in questions if q["split"] == split])
            results[f"{name}/{split}"] = r
            print(f"  {name:21s} {split:8s} {r['questions']:3d} {r['recall@1']:6.3f} {r['recall@3']:6.3f}"
                  f" {r['recall@5']:6.3f} {r['mrr']:6.3f}")
            if args.show_misses and split == "dev":   # only look at dev mistakes when tuning
                for m in r["misses"]:
                    print(f"      miss: {m['q'][:55]!r} gold={m['gold']} rank={m['rank']} top3={m['top3']}")
    out = ROOT / "eval" / "results" / "rag_retrieval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\n  Saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
