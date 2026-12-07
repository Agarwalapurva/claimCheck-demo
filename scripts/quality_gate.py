"""Quality gate for CI: fail if measured quality drops below the floors in
configs/quality_gates.yaml. No LLM calls, no API key.

  matching   Matcher on the TRUE item descriptions of held-out bills 21-50 (synthetic,
             regenerated with the fixed seed). Measures matching alone.
  retrieval  Clause search (hybrid + reranker) on the held-out policy questions. Needs the
             parsed policy wording, which is private (data/private, never on GitHub), so this
             gate is skipped in CI and runs on the owner's machine.

Floors = measured value minus a small margin, set once from a real run; raising quality
means raising the floor in the YAML. Never lower a floor to make a change pass.

Usage:  python scripts/quality_gate.py              (exit code 1 if any gate fails)
"""
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claimcheck.match import FastEmbedder, Matcher, load_config  # noqa: E402
from scripts.build_clauses import DEFAULT_OUT as CLAUSES  # noqa: E402
from scripts.evaluate_matching import REF, load_items, metrics, predict_all  # noqa: E402

GATES = ROOT / "configs" / "quality_gates.yaml"
HELDOUT_FROM = 21          # bills 1-20 are for tuning; 21-50 are held out


def data_fingerprint(files: list[Path]) -> str:
    """Short hash of the answer files, so a CI run can be checked to use the same bills."""
    h = hashlib.sha256()
    for f in files:
        h.update(json.dumps(json.loads(f.read_text(encoding="utf-8")), sort_keys=True).encode())
    return h.hexdigest()[:12]


def matching_scores(embedder) -> dict:
    files = sorted((ROOT / "data" / "synthetic").glob("bill_*.json"))
    heldout = [f for f in files if int(f.stem.split("_")[1]) >= HELDOUT_FROM]
    if len(heldout) < 30:
        sys.exit("Need bills 21-50. Run: python scripts/generate_bills.py --n 50")
    m = metrics(predict_all(Matcher(REF, embedder, load_config()), list(load_items(heldout))))
    m["data_fingerprint"] = data_fingerprint(heldout)
    return m


def retrieval_scores(embedder) -> dict | None:
    if not CLAUSES.exists():
        return None
    from claimcheck.clauses import load_clauses
    from claimcheck.policy_search import ClauseSearcher, FastReranker
    from scripts.evaluate_rag import QUESTIONS, score
    questions = [q for q in yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))["questions"]
                 if q["split"] == "heldout"]
    clauses = load_clauses(CLAUSES)
    r = score(ClauseSearcher(clauses, embedder, reranker=FastReranker()), questions)
    r.pop("misses")
    return r


def check(name: str, scores: dict | None, floors: dict) -> list[str]:
    if scores is None:
        print(f"\n== {name}: SKIPPED (private policy clauses not present)")
        return []
    print(f"\n== {name}")
    failures = []
    for key, floor in floors.items():
        value = scores[key]
        ok = value >= floor
        print(f"  {'PASS' if ok else 'FAIL'}  {key:26s} {value:.3f}   floor {floor:.3f}")
        if not ok:
            failures.append(f"{name}.{key} = {value:.3f} < {floor:.3f}")
    extra = {k: v for k, v in scores.items() if k not in floors}
    print("  info  " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                 for k, v in extra.items()))
    return failures


def main() -> None:
    gates = yaml.safe_load(GATES.read_text(encoding="utf-8"))
    embedder = FastEmbedder()
    matching = matching_scores(embedder)
    if matching["data_fingerprint"] != gates["data_fingerprint"]:
        sys.exit(f"Held-out bills differ from the ones the floors were measured on "
                 f"({matching['data_fingerprint']} != {gates['data_fingerprint']}). "
                 f"Regenerate with: python scripts/generate_bills.py --n 50")
    failures = check("matching (held-out bills 21-50)", matching, gates["matching"])
    failures += check("retrieval (held-out questions)", retrieval_scores(embedder), gates["retrieval"])
    if failures:
        print("\nQUALITY GATE FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("\nQuality gate passed.")


if __name__ == "__main__":
    main()
