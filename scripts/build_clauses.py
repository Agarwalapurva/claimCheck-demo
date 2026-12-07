"""Parse a policy wording PDF into clauses (data/private/, git-ignored).

Usage:
  python scripts/build_clauses.py data/private/policies/new_india_arogya_sanjeevani_NIAHLIP25044V022425.pdf
Download the PDF yourself from the insurer's site (see data/reference/SOURCES.md) into
data/private/policies/. Neither the PDF nor the parsed clauses are committed.
"""
import argparse
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pymupdf  # noqa: E402

from claimcheck.clauses import save_clauses, split_clauses  # noqa: E402

DEFAULT_OUT = ROOT / "data" / "private" / "clauses" / "arogya_sanjeevani_new_india.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    with pymupdf.open(args.pdf) as doc:
        text = "\n".join(p.get_text() for p in doc)
    clauses = split_clauses(text)
    lists = Counter(c.id.split(" #")[0] for c in clauses if "#" in c.id)
    save_clauses(clauses, args.out, {"file": args.pdf.name, "parsed_on": date.today().isoformat()})
    print(f"{len(clauses)} clauses -> {args.out}")
    print(f"Annexure A items per list: {dict(lists)}  (official: I 68, II 37, III 23, IV 18)")


if __name__ == "__main__":
    main()
