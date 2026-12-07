"""Measure OCR quality on scanned synthetic bills, with and without image clean-up.

No LLM involved: OCR text is compared directly with the answer key, so this costs no API
tokens. Metrics (per bill, then pooled):
  number_recall  share of the bill's rates, amounts and totals found exactly in the OCR text
  row_recall     share of line items whose description word AND amount come out on the SAME
                 OCR line (what lets the LLM pair them correctly)
  word_recall    share of description words found
Tune on dev scans (bills 1-20), report on held-out scans (21-50).

Usage:
  python scripts/evaluate_ocr.py --n 20                      # dev: baseline, all steps, ablations
  python scripts/evaluate_ocr.py --start 20 --n 30 --steps grayscale,denoise   # held-out check
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pymupdf  # noqa: E402

from claimcheck.ocr_clean import ALL_STEPS  # noqa: E402
from claimcheck.text_extract import _ocr_image, render_page  # noqa: E402

NUMBER = re.compile(r"\d[\d,]*\.\d{2}")


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3]


def truth_numbers(truth: dict) -> Counter:
    nums = Counter()
    for li in truth["line_items"]:
        nums[f"{li['rate']:,.2f}"] += 1
        nums[f"{li['amount']:,.2f}"] += 1
    for f in ("gross_total", "net_payable") + (("discount",) if truth["discount"] else ()):
        nums[f"{truth[f]:,.2f}"] += 1
    return nums


def score_text(truth: dict, text: str) -> dict:
    tn = truth_numbers(truth)
    found = Counter(NUMBER.findall(text))
    tw = Counter(w for li in truth["line_items"] for w in words(li["description"]))
    ow = Counter(words(text))
    # Row integrity: each truth line needs one OCR line holding its first word and its amount
    free = [(set(words(line)), set(NUMBER.findall(line))) for line in text.splitlines()]
    rows_ok = 0
    for li in truth["line_items"]:
        key = next(iter(words(li["description"])), None)
        amount = f"{li['amount']:,.2f}"
        for k, (ws, ns) in enumerate(free):
            if amount in ns and (key is None or key in ws):
                rows_ok += 1
                free.pop(k)
                break
    return {"numbers": sum(tn.values()), "numbers_found": sum((tn & found).values()),
            "words": sum(tw.values()), "words_found": sum((tw & ow).values()),
            "rows": len(truth["line_items"]), "rows_found": rows_ok}


def evaluate(files: list[Path], steps: tuple[str, ...], extra_tilt: float = 0.0) -> dict:
    tot, pages, secs, per_bill = Counter(), 0, 0.0, {}
    for jf in files:
        truth = json.loads(jf.read_text())
        start = time.perf_counter()
        with pymupdf.open(jf.with_suffix(".pdf")) as doc:
            imgs = [render_page(p) for p in doc]
            if extra_tilt:  # stress test: tilt like a phone photo taken at an angle
                imgs = [im.rotate(extra_tilt, expand=True, fillcolor="white") for im in imgs]
            text = "\n".join(_ocr_image(im, steps) for im in imgs)
            pages += len(doc)
        secs += time.perf_counter() - start
        s = score_text(truth, text)
        per_bill[jf.stem] = s["rows_found"] / s["rows"]
        tot.update(s)
    return {"steps": list(steps), "bills": len(files), "pages": pages,
            "number_recall": tot["numbers_found"] / tot["numbers"],
            "row_recall": tot["rows_found"] / tot["rows"],
            "word_recall": tot["words_found"] / tot["words"],
            "sec_per_page": secs / pages, "row_recall_per_bill": per_bill}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--steps", help="step sets to compare with no clean-up, e.g. "
                                    "'denoise;denoise,deskew' (default: all steps + ablations)")
    ap.add_argument("--extra-tilt", type=float, default=0.0, help="stress test: extra tilt in degrees")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    files = [f for f in sorted((ROOT / "data" / "synthetic").glob("bill_*.json"))[args.start: args.start + args.n]
             if json.loads(f.read_text())["_meta"]["scanned"]]
    if not files:
        sys.exit("No scanned bills in that range.")
    if args.steps:
        configs = {"none": ()}
        configs.update({grp: tuple(s for s in grp.split(",") if s) for grp in args.steps.split(";") if grp})
    else:
        configs = {"none": (), "all": ALL_STEPS}
        configs.update({f"all - {s}": tuple(x for x in ALL_STEPS if x != s) for s in ALL_STEPS})

    tilt = f", extra tilt {args.extra_tilt} deg" if args.extra_tilt else ""
    print(f"{len(files)} scanned bills{tilt}: {', '.join(f.stem for f in files)}\n")
    print(f"  {'config':22s} {'numbers':>8s} {'rows':>8s} {'words':>8s} {'s/page':>8s}")
    results = {}
    for name, steps in configs.items():
        r = evaluate(files, steps, args.extra_tilt)
        results[name] = r
        print(f"  {name:22s} {r['number_recall']:8.3f} {r['row_recall']:8.3f} {r['word_recall']:8.3f}"
              f" {r['sec_per_page']:8.2f}", flush=True)

    out = ROOT / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    name = f"ocr_{args.start + 1}_{args.start + args.n}{'_' + args.tag if args.tag else ''}.json"
    (out / name).write_text(json.dumps(results, indent=2))
    print(f"\n  Saved to eval/results/{name}")


if __name__ == "__main__":
    main()
