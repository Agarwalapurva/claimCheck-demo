"""Measure how well the Matcher labels bill items, using the synthetic answer files.

It uses the TRUE descriptions from the JSON files (no LLM, free and fast), so this
measures matching alone. Full-pipeline evaluation (LLM + matching) comes later.

Usage:
  python scripts/evaluate_matching.py              # BM25 + embeddings
  python scripts/evaluate_matching.py --no-embed   # BM25 only (to compare)
  python scripts/evaluate_matching.py --tune       # pick thresholds on bills 1-25, report on 26-50
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claimcheck.match import Matcher, MatchResult, load_config  # noqa: E402
from claimcheck.schemas import PayableStatus  # noqa: E402

REF = ROOT / "data" / "reference" / "irdai_non_payable_items.csv"
NP = PayableStatus.NON_PAYABLE.value


def load_items(files):
    for f in files:
        for li in json.loads(f.read_text())["line_items"]:
            yield li


def predict_all(matcher, items):
    return [(li, matcher.match(li["description"], li["category"])) for li in items]


def metrics(pairs) -> dict:
    tp = sum(1 for li, m in pairs if li["payable_status"] == NP and m.status.value == NP)
    fp = sum(1 for li, m in pairs if li["payable_status"] != NP and m.status.value == NP)
    fn = sum(1 for li, m in pairs if li["payable_status"] == NP and m.status.value != NP)
    correct_ref = sum(1 for li, m in pairs if li["payable_status"] == NP and m.status.value == NP
                      and m.reference_item == li["reference_item"])
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "items": len(pairs),
        "status_accuracy": sum(1 for li, m in pairs if li["payable_status"] == m.status.value) / len(pairs),
        "non_payable_precision": p,
        "non_payable_recall": r,
        "non_payable_f1": 2 * p * r / (p + r) if p + r else 0.0,
        "reference_item_accuracy": correct_ref / tp if tp else 0.0,
        "false_positives": fp,
        "false_negatives": fn,
    }


def print_metrics(title, m):
    print(f"\n== {title} ==")
    for k, v in m.items():
        print(f"  {k:26s} {v:.3f}" if isinstance(v, float) else f"  {k:26s} {v}")


def print_errors(pairs, limit=15):
    errs = [(li, m) for li, m in pairs if li["payable_status"] != m.status.value
            or (li["payable_status"] == NP and m.reference_item != li["reference_item"])]
    print(f"\n  Errors ({len(errs)}), first {min(limit, len(errs))}:")
    for li, m in errs[:limit]:
        print(f"   - '{li['description']}': truth={li['payable_status']}/{li['reference_item']} "
              f"pred={m.status.value}/{m.reference_item} (best='{m.candidate}', "
              f"lex={m.lexical:.2f}, sem={m.semantic:.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()

    files = sorted((ROOT / "data" / "synthetic").glob("bill_*.json"))
    if not files:
        sys.exit("No synthetic bills found. Run: python scripts/generate_bills.py --n 50")
    embedder = None
    if not args.no_embed:
        from claimcheck.match import FastEmbedder
        embedder = FastEmbedder()
    cfg = load_config()
    label = "BM25 only" if args.no_embed else "BM25 + embeddings"

    if not args.tune:
        pairs = predict_all(Matcher(REF, embedder, cfg), list(load_items(files)))
        m = metrics(pairs)
        print_metrics(f"{label}, all {len(files)} bills", m)
        print_errors(pairs)
        out = ROOT / "eval" / "results"
        out.mkdir(parents=True, exist_ok=True)
        name = "matching_bm25.json" if args.no_embed else "matching_hybrid.json"
        (out / name).write_text(json.dumps({"config": cfg, "metrics": m}, indent=2))
        print(f"\n  Saved to eval/results/{name}")
        return

    # Tuning: choose thresholds on the first half, report on the unseen second half.
    # Speed trick: the chosen candidate and its two scores don't depend on the
    # thresholds, so we compute them ONCE per item, then try every threshold pair
    # on those stored scores (no re-searching, no re-embedding).
    half = len(files) // 2
    dev, test = list(load_items(files[:half])), list(load_items(files[half:]))
    never = {**cfg, "lexical_threshold": 9.0, "semantic_threshold": 9.0}
    matcher = Matcher(REF, embedder, never)
    print(f"Scoring {len(dev) + len(test)} items once...")
    dev_scored, test_scored = predict_all(matcher, dev), predict_all(matcher, test)

    def apply(scored, lt, st):
        out = []
        for li, m in scored:
            if m.status == PayableStatus.SUBJECT_TO_LIMIT:
                out.append((li, m))
                continue
            hit = m.lexical >= lt or m.semantic >= st
            out.append((li, MatchResult(PayableStatus.NON_PAYABLE if hit else PayableStatus.PAYABLE,
                                        m.candidate if hit else None, m.reason,
                                        m.lexical, m.semantic, m.candidate)))
        return out

    lex_grid = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    sem_grid = [0.75, 0.80, 0.825, 0.85, 0.875, 0.90, 0.925, 0.95, 1.01]
    if args.no_embed:
        sem_grid = [1.01]  # embeddings off: the semantic rule never fires
    best = max(((metrics(apply(dev_scored, lt, st))["non_payable_f1"], lt, st)
                for lt, st in itertools.product(lex_grid, sem_grid)), key=lambda x: x[0])
    f1, lt, st = best
    print(f"\nBest on dev (bills 1-{half}): lexical={lt}, semantic={st}, F1={f1:.3f}")
    pairs = apply(test_scored, lt, st)
    print_metrics(f"{label}, held-out bills {half + 1}-{len(files)}", metrics(pairs))
    print_errors(pairs)
    print("\n  If these look good, copy the two thresholds into configs/matching.yaml")


if __name__ == "__main__":
    main()
