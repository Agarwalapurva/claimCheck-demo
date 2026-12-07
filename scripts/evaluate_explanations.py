"""Evaluate deduction explanations: right clause, genuine quote, no invented numbers.

Runs on the ANSWER-KEY bills (not extracted ones), so extraction mistakes don't mix in.
The correct clause for every deduction is known from the synthetic data:
  rules -> fixed clauses (room cap 4.1, proportionate 4.1 Note, co-pay 9.5, ambulance 4.1.1 ...)
  non-payable items -> the Annexure A item whose name matches the item's IRDAI canonical name
Metrics (per deduction):
  retrieval@3        correct clause among the clauses offered to the LLM
  cited_correct      final answer cites a correct clause with a verified quote
  cited_wrong        verified quote, but from a wrong clause (the dangerous case)
  not_found          fell back to the template ("Not found in policy wording")
  first_try_pass     LLM answer passed every check on the first attempt
Usage:
  python scripts/evaluate_explanations.py --n 20              # dev bills 1-20
  python scripts/evaluate_explanations.py --start 20 --n 30   # held-out, once
  python scripts/evaluate_explanations.py --n 20 --no-llm     # retrieval + templates only
"""
import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claimcheck.clauses import load_clauses  # noqa: E402
from claimcheck.explain import Explainer  # noqa: E402
from claimcheck.llm import LLMUnavailableError, get_client  # noqa: E402
from claimcheck.payout import compute_payout  # noqa: E402
from claimcheck.policy_search import ClauseSearcher  # noqa: E402
from claimcheck.schemas import Bill  # noqa: E402
from scripts.build_clauses import DEFAULT_OUT  # noqa: E402

RULE_GOLD = {
    "Room rent above limit": {"4.1", "12"},
    "ICU above limit": {"4.1", "12"},
    "Proportionate deduction": {"4.1 Note"},
    "Ambulance above limit": {"4.1.1"},
    "Co-payment": {"9.5", "12"},
    "Above sum insured": {"4.1", "3.53"},
}


def key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def gold_for(e, annex: dict[str, set[str]]) -> set[str]:
    d = e.deduction
    if d.kind == "Non-payable items":
        return annex.get(key(d.reference_item or ""), set())
    return RULE_GOLD.get(d.kind, set())


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if not DEFAULT_OUT.exists():
        sys.exit(f"No parsed clauses at {DEFAULT_OUT}. Run scripts/build_clauses.py first.")

    from claimcheck.match import FastEmbedder
    from claimcheck.policy_search import FastReranker
    clauses = load_clauses(DEFAULT_OUT)
    annex = defaultdict(set)
    for c in clauses:
        if "#" in c.id:
            annex[key(c.title)].add(c.id)
    searcher = ClauseSearcher(clauses, FastEmbedder(), reranker=FastReranker())   # tuned config
    explainer = Explainer(clauses, searcher, None if args.no_llm else get_client("groq"))

    files = sorted((ROOT / "data" / "synthetic").glob("bill_*.json"))[args.start: args.start + args.n]
    rows, stopped, start = [], None, time.perf_counter()
    for jf in files:
        data = json.loads(jf.read_text())
        bill = Bill.model_validate(data)
        payout = compute_payout(bill, data["_meta"]["sum_insured"])
        try:
            explanations = explainer.explain(bill, payout)
        except LLMUnavailableError as e:
            stopped = f"Stopped at {jf.name} ({len({r['bill'] for r in rows})} bills done): {e}"
            break
        for e in explanations:
            gold = gold_for(e, annex)
            ok = bool(e.citation and e.citation.ok)
            rows.append({"bill": jf.name, "kind": e.deduction.kind, "item": e.deduction.item,
                         "has_gold": bool(gold), "retrieval@3": bool(gold & set(e.offered)),
                         "cited_correct": ok and e.citation.clause_id in gold,
                         "cited_wrong": ok and e.citation.clause_id not in gold,
                         "not_found": not ok, "llm": e.source == "llm",
                         "first_try_pass": e.source == "llm" and not e.first_try_issues,
                         "cited": e.cited, "text": e.text,
                         "first_try_issues": e.first_try_issues,
                         "last_issues": e.last_issues if e.source == "template" else []})
        print(f"{jf.name}: {len(explanations)} deductions", flush=True)

    scored = [r for r in rows if r["has_gold"]]

    def rates(rs):
        n = max(len(rs), 1)
        return {"deductions": len(rs), **{m: sum(r[m] for r in rs) / n for m in
                ("retrieval@3", "cited_correct", "cited_wrong", "not_found", "first_try_pass")}}

    overall = rates(scored)
    by_kind = {k: rates([r for r in scored if r["kind"] == k]) for k in sorted({r["kind"] for r in scored})}
    print(f"\n== {'Retrieval + templates only' if args.no_llm else 'With LLM'} "
          f"(bills {args.start + 1}-{args.start + len(files)}) ==")
    print(f"  deductions without a known gold clause (excluded): {len(rows) - len(scored)}")
    print(f"  {'kind':26s} {'n':>4s} {'ret@3':>7s} {'correct':>8s} {'wrong':>7s} {'notfound':>9s} {'1st-try':>8s}")
    for name, r in [("ALL", overall)] + list(by_kind.items()):
        print(f"  {name:26s} {r['deductions']:4d} {r['retrieval@3']:7.3f} {r['cited_correct']:8.3f}"
              f" {r['cited_wrong']:7.3f} {r['not_found']:9.3f} {r['first_try_pass']:8.3f}")
    tokens = sum(c.input_tokens + c.output_tokens for c in explainer.calls)
    print(f"\n  LLM calls {len(explainer.calls)}, tokens {tokens}, time {time.perf_counter() - start:.0f} s")
    reasons = Counter(i.split(":")[0].split(";")[0][:60] for r in scored if r["not_found"] for i in r["last_issues"])
    for reason, n in reasons.most_common(5):
        print(f"   not-found reason x{n}: {reason}")
    wrong = [r for r in scored if r["cited_wrong"]][:8]
    for r in wrong:
        print(f"   wrong clause: {r['bill']} {r['kind']} / {r['item']!r} -> {r['cited'][:90]}")
    if stopped:
        print(f"  WARNING (infrastructure, not a failure): {stopped}")
    out = ROOT / "eval" / "results" / f"explain_{args.start + 1}_{args.start + len(files)}" \
                                      f"{'_nollm' if args.no_llm else ''}{'_' + args.tag if args.tag else ''}.json"
    out.write_text(json.dumps({"overall": overall, "by_kind": by_kind, "rows": rows, "stopped": stopped,
                               "tokens": tokens}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
