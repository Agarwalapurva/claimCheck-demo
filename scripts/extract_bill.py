"""Command-line tool: extract one bill and print the result.

Usage:
  python scripts/extract_bill.py data/synthetic/bill_0001.pdf
  python scripts/extract_bill.py data/synthetic/bill_0001.pdf --provider ollama
  python scripts/extract_bill.py data/synthetic/bill_0001.pdf --sum-insured 300000
"""
import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claimcheck.llm import get_client  # noqa: E402
from claimcheck.match import Matcher  # noqa: E402
from claimcheck.pipeline import run_pipeline  # noqa: E402

REF = ROOT / "data" / "reference" / "irdai_non_payable_items.csv"


def print_payout(p) -> None:
    print(f"\n== Estimated payout (sum insured Rs {p.sum_insured:,}) ==  ESTIMATE ONLY, not a claim decision")
    print(f"Eligible room rent Rs {p.eligible_room_per_day:,}/day; proportion ratio {p.proportion_ratio:.4f}")
    for i in p.items:
        if i.reason:
            print(f"  - {i.description[:40]:40s} {i.billed:>10,.2f} -> {i.admissible:>10,.2f}  {i.reason}")
    print(f"\n  Billed (after discount)  Rs {p.net_billed:>12,.2f}")
    for reason, amt in p.deductions_by_reason.items():
        print(f"  - {reason:22s} Rs {amt:>12,.2f}")
    print(f"  Estimated payout         Rs {p.estimated_payout:>12,.2f}")
    print(f"  You pay                  Rs {p.patient_pays:>12,.2f}")
    print("\n  Please note:")
    for c in p.caveats:
        print(f"  * {c}")


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--provider", default="groq", choices=["groq", "ollama"])
    ap.add_argument("--no-embed", action="store_true", help="match with BM25 only")
    ap.add_argument("--json", action="store_true", help="print the full JSON")
    ap.add_argument("--sum-insured", type=float, help="also estimate the payout (e.g. 300000)")
    args = ap.parse_args()

    embedder = None
    if not args.no_embed:
        from claimcheck.match import FastEmbedder
        embedder = FastEmbedder()
    result = run_pipeline(args.file, get_client(args.provider), Matcher(REF, embedder),
                          sum_insured=args.sum_insured)
    ex = result.extraction
    if args.json:
        print(ex.bill.model_dump_json(indent=2))
    print(f"\n{'Item':42s} {'Amount':>10s}  Status")
    for li in ex.bill.line_items:
        ref = f" ({li.reference_item})" if li.reference_item else ""
        print(f"{li.description[:42]:42s} {li.amount:10,.2f}  {li.payable_status.value}{ref}")
    for w in ex.warnings:  # e.g. bed days don't match the stay: shown, never auto-corrected
        print(f"\n  WARNING: {w}")
    if result.payout:
        print_payout(result.payout)
    print(f"\npages={result.pages} ocr_pages={result.ocr_pages} masked={result.pii_masked}")
    print(f"attempts={ex.attempts} tokens={ex.total_tokens} latency={ex.total_latency_ms:.0f} ms")


if __name__ == "__main__":
    main()
