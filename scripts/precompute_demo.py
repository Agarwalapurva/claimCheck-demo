"""Run the real pipeline on the demo's sample bills and save the reports for the static demo.

Free Hugging Face Spaces can only serve static files, so the public demo shows results that
this script produced with the real pipeline (OCR, PII masking, LLM extraction, matching,
payout, cited explanations). Nothing is edited by hand: the page renders these files as saved.

  python scripts/precompute_demo.py            # skips samples already done
  python scripts/precompute_demo.py --force    # re-run all (uses Groq tokens)
Writes demo/results/<sample>.json
"""
import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claimcheck.demo import SAMPLES, SAMPLES_DIR  # noqa: E402

OUT = ROOT / "demo" / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    from dotenv import load_dotenv

    from claimcheck.api import build_processor
    load_dotenv(ROOT / ".env")
    OUT.mkdir(parents=True, exist_ok=True)
    processor = build_processor()
    if processor is None:
        sys.exit("No processor")
    for title, (pdf, si) in SAMPLES.items():
        out = OUT / (Path(pdf).stem + ".json")
        if out.exists() and not args.force:
            print(f"skip   {pdf} (already done)")
            continue
        t = time.perf_counter()
        report = processor(SAMPLES_DIR / pdf, si)
        record = {"title": title, "pdf": pdf, "sum_insured": si, "generated_on": date.today().isoformat(),
                  "model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
                  "report": json.loads(report.model_dump_json())}
        out.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
        cited = sum(1 for d in report.deductions if d.citation)
        print(f"done   {pdf}: payout {report.estimated_payout}, {len(report.lines)} lines, "
              f"{cited}/{len(report.deductions)} cited, {time.perf_counter() - t:.0f} s")


if __name__ == "__main__":
    main()
