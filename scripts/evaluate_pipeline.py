"""End-to-end evaluation: run the REAL pipeline (text/OCR -> masking -> LLM -> matching)
on synthetic bills and compare every field with the answer files.

Reports overall scores, a breakdown by layout (simple / sectioned / dated) and by
scanned vs digital, plus cost and speed (tokens, p50/p95 latency).

Usage:
  python scripts/evaluate_pipeline.py --n 20               # first 20 bills, Groq
  python scripts/evaluate_pipeline.py --n 20 --no-embed    # matching with BM25 only
  python scripts/evaluate_pipeline.py --provider ollama    # local model (Weekend 11)
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claimcheck.extract import SYSTEM_PROMPT  # noqa: E402
from claimcheck.llm import LLMUnavailableError, get_client  # noqa: E402
from claimcheck.match import Matcher, lexical_similarity  # noqa: E402
from claimcheck.payout import compute_payout  # noqa: E402
from claimcheck.pipeline import run_pipeline  # noqa: E402
from claimcheck.schemas import Bill  # noqa: E402
from claimcheck.text_extract import OCR_CLEAN_STEPS  # noqa: E402

REF = ROOT / "data" / "reference" / "irdai_non_payable_items.csv"
HEADER_FIELDS = ["bill_number", "admission_date", "discharge_date", "room_type", "room_rent_per_day"]
TOTAL_FIELDS = ["gross_total", "discount", "net_payable"]


def same_number(a, b) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) < 0.51


def norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def align(truth_items: list[dict], pred_items: list[dict]) -> list[tuple[dict, dict | None]]:
    """Pair each true line with the extracted line that best matches it.

    Same amount + similar description is the strongest evidence; each extracted line
    can be used once (bills often repeat the same medicine on several days)."""
    used, pairs = set(), []
    for t in truth_items:
        best, best_score = None, 0.0
        for j, p in enumerate(pred_items):
            if j in used:
                continue
            sim = lexical_similarity(t["description"], p["description"])
            if norm(t["description"]) == norm(p["description"]):
                sim = 1.0
            score = sim + (0.5 if same_number(t["amount"], p["amount"]) else 0.0)
            if score > best_score:
                best, best_score = j, score
        if best is not None and best_score >= 0.9:  # needs either the amount or a strong name match
            used.add(best)
            pairs.append((t, pred_items[best]))
        else:
            pairs.append((t, None))
    return pairs


def score_payout(truth: dict, pred: dict, sum_insured: float) -> dict:
    """Same payout engine on the true bill and on the extracted bill: the difference is the
    rupee cost of extraction/matching mistakes (the payout rules have their own unit tests)."""
    expected = compute_payout(Bill.model_validate(truth), sum_insured).estimated_payout
    got = compute_payout(Bill.model_validate(pred), sum_insured).estimated_payout
    err = abs(float(got - expected))
    return {"payout_expected": float(expected), "payout_got": float(got), "payout_abs_error": err,
            "payout_exact": int(err < 0.01)}


def score_bill(truth: dict, pred: dict | None, sum_insured: float | None = None) -> dict:
    s = {"truth_items": len(truth["line_items"])}
    if pred is None:
        s.update(failed=1, pred_items=0, matched=0)
        return s
    s["failed"] = 0
    s["pred_items"] = len(pred["line_items"])
    pairs = align(truth["line_items"], pred["line_items"])
    matched = [(t, p) for t, p in pairs if p]
    s["matched"] = len(matched)
    s["description_exact"] = sum(norm(t["description"]) == norm(p["description"]) for t, p in matched)
    for f in ("quantity", "rate", "amount"):
        s[f"{f}_exact"] = sum(same_number(t[f], p[f]) for t, p in matched)
    s["category_exact"] = sum(t["category"] == p["category"] for t, p in matched)
    s["status_exact"] = sum(t["payable_status"] == p["payable_status"] for t, p in matched)
    s["np_tp"] = sum(t["payable_status"] == "non_payable" and p["payable_status"] == "non_payable" for t, p in matched)
    s["np_true"] = sum(t["payable_status"] == "non_payable" for t in truth["line_items"])
    s["np_pred"] = sum(p["payable_status"] == "non_payable" for p in pred["line_items"])
    s["header_exact"] = sum(norm(truth[f]) == norm(pred[f]) if f != "room_rent_per_day"
                            else same_number(truth[f], pred[f]) for f in HEADER_FIELDS)
    s["totals_exact"] = sum(same_number(truth[f], pred[f]) for f in TOTAL_FIELDS)
    s["bill_perfect"] = int(s["matched"] == s["truth_items"] == s["pred_items"]
                            and s["amount_exact"] == s["matched"] and s["totals_exact"] == 3)
    if sum_insured:
        s.update(score_payout(truth, pred, sum_insured))
    return s


def summarise(rows: list[dict]) -> dict:
    tot = defaultdict(float)
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (int, float)):
                tot[k] += v
    m = max(tot["matched"], 1)
    ok = [r for r in rows if not r["failed"]]
    p = tot["np_tp"] / tot["np_pred"] if tot["np_pred"] else 0.0
    rc = tot["np_tp"] / tot["np_true"] if tot["np_true"] else 0.0
    out = {
        "bills": len(rows),
        "extraction_success_rate": len(ok) / len(rows),
        "item_recall": tot["matched"] / max(tot["truth_items"], 1),
        "item_precision": tot["matched"] / max(tot["pred_items"], 1),
        "description_exact": tot["description_exact"] / m,
        "quantity_exact": tot["quantity_exact"] / m,
        "rate_exact": tot["rate_exact"] / m,
        "amount_exact": tot["amount_exact"] / m,
        "category_exact": tot["category_exact"] / m,
        "header_fields_exact": tot["header_exact"] / max(len(ok) * len(HEADER_FIELDS), 1),
        "totals_exact": tot["totals_exact"] / max(len(ok) * len(TOTAL_FIELDS), 1),
        "bills_fully_correct": tot["bill_perfect"] / len(rows),
        "status_accuracy": tot["status_exact"] / m,
        "non_payable_precision": p,
        "non_payable_recall": rc,
        "non_payable_f1": 2 * p * rc / (p + rc) if p + rc else 0.0,
    }
    paid = [r for r in ok if "payout_exact" in r]
    if paid:
        expected_total = sum(r["payout_expected"] for r in paid)
        out["payout_bills"] = len(paid)
        out["payout_exact"] = sum(r["payout_exact"] for r in paid) / len(paid)  # to the paisa
        out["payout_mean_abs_error_rs"] = sum(r["payout_abs_error"] for r in paid) / len(paid)
        out["payout_max_abs_error_rs"] = max(r["payout_abs_error"] for r in paid)
        out["payout_error_pct_of_total"] = (100 * sum(r["payout_abs_error"] for r in paid) / expected_total
                                            if expected_total else 0.0)
    checked = [r for r in ok if "days_flag" in r]
    if checked:  # bed-days check: how often it re-asks / warns, and whether warnings are useful
        out["days_reread_rate"] = sum(r["days_rechecked"] for r in checked) / len(checked)
        out["days_warning_rate"] = sum(r["days_flag"] for r in checked) / len(checked)
        flagged = [r for r in checked if r["days_flag"] and "payout_exact" in r]
        wrong = [r for r in checked if r.get("payout_exact") == 0]
        out["days_warning_precision"] = (sum(1 - r["payout_exact"] for r in flagged) / len(flagged)
                                         if flagged else float("nan"))   # warned bills that were wrong
        out["payout_errors_warned"] = (sum(r["days_flag"] for r in wrong) / len(wrong)
                                       if wrong else float("nan"))        # wrong bills that were warned
    lat = sorted(r["latency_ms"] for r in ok if "latency_ms" in r)
    if lat:
        out["latency_p50_ms"] = statistics.median(lat)
        out["latency_p95_ms"] = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))]
        out["avg_tokens_per_bill"] = sum(r["tokens"] for r in ok) / len(ok)
        out["avg_llm_attempts"] = sum(r["attempts"] for r in ok) / len(ok)
    return out


def print_table(title: str, groups: dict[str, list[dict]]) -> None:
    keys = ["bills", "extraction_success_rate", "item_recall", "item_precision", "amount_exact",
            "category_exact", "totals_exact", "bills_fully_correct", "non_payable_f1",
            "payout_exact", "payout_mean_abs_error_rs"]
    names = list(groups)
    summ = {g: summarise(rows) for g, rows in groups.items() if rows}
    print(f"\n== {title} ==")
    print(f"  {'metric':26s}" + "".join(f"{n:>12s}" for n in names))
    for k in keys:
        vals = [summ[n].get(k) if n in summ else None for n in names]
        cells = "".join(f"{'-':>12s}" if v is None else (f"{v:12d}" if k == "bills" else f"{v:12.3f}")
                        for v in vals)
        print(f"  {k:26s}{cells}")


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="number of bills to evaluate")
    ap.add_argument("--start", type=int, default=0,
                    help="skip this many bills first (dev = bills 1-20, held-out = --start 20)")
    ap.add_argument("--tag", default="", help="suffix for the results file name")
    ap.add_argument("--resume", action="store_true",
                    help="keep bills already scored in this results file; run only the pending ones")
    ap.add_argument("--provider", default="groq", choices=["groq", "ollama"])
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "synthetic")
    args = ap.parse_args()

    files = sorted(args.data.glob("bill_*.json"))[args.start: args.start + args.n]
    if not files:
        sys.exit("No bills found. Run: python scripts/generate_bills.py --n 50")
    embedder = None
    if not args.no_embed:
        from claimcheck.match import FastEmbedder
        print("Loading embedding model...", flush=True)
        embedder = FastEmbedder()
    matcher = Matcher(REF, embedder)
    llm = get_client(args.provider)

    out = ROOT / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    name = f"pipeline_{args.provider}{'_bm25' if args.no_embed else ''}{'_' + args.tag if args.tag else ''}.json"
    settings = {"start": args.start, "n": len(files), "model": getattr(llm, "model", None),
                "reasoning_effort": getattr(llm, "reasoning_effort", None),
                "max_tokens": getattr(llm, "max_tokens", None),
                "ocr_clean_steps": list(OCR_CLEAN_STEPS),
                "prompt_sha": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12],
                "days_check": True}

    rows, failures, stopped = [], [], None
    if args.resume and (out / name).exists():
        previous = json.loads((out / name).read_text())
        if previous.get("settings") != settings:  # never mix two versions of the pipeline
            sys.exit(f"Cannot resume: settings changed since the first run.\n"
                     f"  before: {previous.get('settings')}\n  now:    {settings}")
        rows, failures = previous["bills"], [tuple(f) for f in previous["failures"]]
        print(f"Resuming: {len(rows)} bills already scored, {len(files) - len(rows)} to go", flush=True)
    done = {r["file"] for r in rows}

    for i, jf in enumerate(files, 1):
        if jf.name in done:
            continue
        truth = json.loads(jf.read_text())
        meta = truth.get("_meta", {"layout": "simple", "scanned": False})
        start = time.perf_counter()
        try:
            res = run_pipeline(jf.with_suffix(".pdf"), llm, matcher)
            pred = res.extraction.bill.model_dump(mode="json")
            row = score_bill(truth, pred, meta.get("sum_insured"))
            row.update(tokens=res.extraction.total_tokens, attempts=res.extraction.attempts,
                       latency_ms=(time.perf_counter() - start) * 1000, ocr_pages=res.ocr_pages,
                       days_rechecked=int(res.extraction.days_rechecked),
                       days_flag=int(bool(res.extraction.warnings)))
        except LLMUnavailableError as e:  # infrastructure (quota/network/key), not the bill's
            stopped = f"Stopped early at {jf.name} ({len(rows)} bills scored): {e}"  # fault: stop,
            print(f"\n{stopped}", flush=True)                                        # rerun later
            break
        except Exception as e:  # a failed bill counts against us, it doesn't stop the run
            row = score_bill(truth, None)
            failures.append((jf.name, f"{type(e).__name__}: {str(e)[:200]}"))
            if getattr(e, "last_reply", ""):  # keep the raw answer so we can see what went wrong
                failed_dir = ROOT / "eval" / "results" / "failed"
                failed_dir.mkdir(parents=True, exist_ok=True)
                (failed_dir / f"{jf.stem}_{args.provider}.txt").write_text(f"{e}\n\n{e.last_reply}")
        row.update(file=jf.name, layout=meta["layout"], scanned=meta["scanned"])
        rows.append(row)
        flag = "FAILED" if row["failed"] else f"{row['matched']}/{row['truth_items']} items"
        print(f"[{i}/{len(files)}] {jf.name} ({meta['layout']}{', scanned' if meta['scanned'] else ''}): {flag}",
              flush=True)

    if not rows:
        sys.exit(stopped or "Nothing was scored.")
    overall = summarise(rows)
    print("\n== Overall ==")
    for k, v in overall.items():
        print(f"  {k:26s} {v:.3f}" if isinstance(v, float) else f"  {k:26s} {v}")
    print_table("By layout", {l: [r for r in rows if r["layout"] == l] for l in ("simple", "sectioned", "dated")})
    print_table("Digital vs scanned", {"digital": [r for r in rows if not r["scanned"]],
                                       "scanned": [r for r in rows if r["scanned"]]})
    if failures:
        print("\n  Failures:")
        for bill_name, err in failures:
            print(f"   - {bill_name}: {err}")

    scored = {r["file"] for r in rows}
    pending = [f.name for f in files if f.name not in scored]  # infrastructure errors, not failures
    (out / name).write_text(json.dumps({"settings": settings, "overall": overall, "bills": rows,
                                        "failures": failures, "pending": pending,
                                        "stopped_early": stopped}, indent=2))
    print(f"\n  Saved to eval/results/{name}")
    if pending:
        print(f"  INCOMPLETE: {len(pending)} bills not scored because of infrastructure errors "
              f"(not counted as failures).\n  Rerun them with the same command plus --resume.")
        if stopped:
            print(f"  {stopped}")


if __name__ == "__main__":
    main()
