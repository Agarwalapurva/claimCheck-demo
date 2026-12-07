"""Build the Hugging Face Space folder (dist/hf_space) and optionally upload it.

The Space is a copy of only what the demo image needs (code, public reference data, sample
synthetic bills, Dockerfile) plus a Space card (README with `sdk: docker`). It never contains
.env, data/private, tests or generated data; the build refuses if anything like that slips in.

  python scripts/build_space.py                          # build dist/hf_space, inspect it
  python scripts/build_space.py --upload <user>/claimcheck   # also upload (needs HF_TOKEN with write)
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "hf_space"
INCLUDE = ["Dockerfile", ".dockerignore", "requirements.txt", "requirements-demo.txt",
           "claimcheck", "configs", "data/reference", "demo"]
FORBIDDEN = (".env", "data/private", "data/synthetic", "tests", "eval")

SPACE_CARD = """---
title: ClaimCheck
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Estimate what Arogya Sanjeevani pays for a hospital bill
---

# ClaimCheck demo

Estimates what an IRDAI **Arogya Sanjeevani** health insurance policy pays for an itemised
Indian hospital bill, line by line, with each deduction explained and cited to the policy.

**Demo with synthetic bills. Do not upload real medical bills.**

Code, architecture and held-out evaluation: https://github.com/Agarwalapurva/claimcheck-demo
"""


def build() -> Path:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for rel in INCLUDE:
        src, dst = ROOT / rel, OUT / rel
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    (OUT / "README.md").write_text(SPACE_CARD, encoding="utf-8")
    bad = [p for p in OUT.rglob("*") if any(str(p.relative_to(OUT)).replace("\\", "/").startswith(f)
                                            for f in FORBIDDEN)]
    if bad:
        sys.exit(f"Refusing: private or test files in the Space bundle: {bad}")
    return OUT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", metavar="USER/SPACE", help="upload to this Hugging Face Space")
    args = ap.parse_args()
    out = build()
    files = [p for p in out.rglob("*") if p.is_file()]
    print(f"Built {out} ({len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB)")
    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.upload_folder(folder_path=str(out), repo_id=args.upload, repo_type="space",
                          delete_patterns=["*"],                 # mirror: remove files we no longer ship
                          commit_message="Update ClaimCheck demo")
        print(f"Uploaded. The Space rebuilds now: https://huggingface.co/spaces/{args.upload}")


if __name__ == "__main__":
    main()
