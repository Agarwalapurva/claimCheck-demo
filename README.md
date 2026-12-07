# ClaimCheck – what will my health insurance actually pay?

[![CI](https://github.com/Agarwalapurva/claimcheck-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/Agarwalapurva/claimcheck-demo/actions/workflows/ci.yml)

**Live demo:** [huggingface.co/spaces/apurvaaaaa/claimcheck](https://huggingface.co/spaces/apurvaaaaa/claimcheck) · results from the real pipeline on synthetic bills

Upload an itemised Indian hospital bill and ClaimCheck estimates, line by line, how much an
**Arogya Sanjeevani** health insurance policy will pay, how much you will pay, and **why**, with
each deduction backed by a quote from the policy wording that is checked to really be there.

> Estimates only. Not a claim decision and not financial or medical advice.

## The problem

In India, patients often learn only at discharge that a large part of the hospital bill is
not covered. Gloves, admission kits and attendant charges are non-payable under IRDAI's rules,
the room rent is capped per day, and a room above the cap **proportionately cuts most other
charges** too. The rules are public but spread across a long policy document and IRDAI's lists
of 146 non-payable items. ClaimCheck applies them to a real bill in seconds and explains every
rupee it deducts.

## How it works (6 steps)

1. **Read the bill.** PyMuPDF takes the text of digital PDFs; scanned pages and photos go through
   Tesseract OCR after image clean-up (grayscale + denoise, chosen by measurement).
2. **Hide personal data.** Patient name, phone, Aadhaar, PAN, hospital IDs and emails are masked
   *before* any text leaves the machine.
3. **Extract line items with an LLM** (Groq, `gpt-oss-120b`) into a strict Pydantic schema.
   Code checks quantity × rate = amount, items add up to the total, and bed-days match the stay;
   on failure the error goes back to the LLM for one more try. The LLM **only reads**: it never
   decides what is payable and never does arithmetic.
4. **Match every line to IRDAI's non-payable lists** with hybrid search: BM25 over words and
   character trigrams + `bge-small` embeddings, fused with Reciprocal Rank Fusion, then a
   threshold decides "non-payable" or "payable".
5. **Compute the payout** with a plain, tested Python rules engine (Decimal money, every limit
   read from a YAML file of the policy): room and ICU caps, proportionate deduction, 5% co-pay,
   ambulance cap, sum-insured cap.
6. **Explain each deduction with a verified citation (RAG).** The policy wording is split into
   clauses; hybrid search + a cross-encoder reranker finds the relevant ones; the LLM writes the
   explanation and quotes the clause. Code then checks that the quote really appears in that
   clause and contains the rule's own numbers. If it cannot be verified, the report says
   **"Not found in policy wording"** instead of inventing a reason.

## Architecture

```mermaid
flowchart LR
    U[Client] -->|POST /claims<br/>PDF or photo| API[FastAPI]
    API -->|store claim + file| DB[(PostgreSQL<br/>claims table = job queue)]
    U -->|GET /claims/id<br/>poll status / report| API
    W1[Worker 1] -->|FOR UPDATE SKIP LOCKED| DB
    W2[Worker 2] -->|FOR UPDATE SKIP LOCKED| DB
    W1 --> P[Pipeline: OCR → PII mask → LLM extraction → matching → payout → cited explanations]
    P -->|masked text only| G[Groq LLM]
    P -->|report; file wiped| DB
```

- **API returns at once** (202 + claim ID); processing (~15–40 s) runs in separate workers.
- **PostgreSQL is also the job queue**: `SELECT … FOR UPDATE SKIP LOCKED` lets several workers
  run without ever taking the same claim (tested on real PostgreSQL: with the lock removed,
  32 of 40 claims were taken twice; with it, none). No Redis needed at this scale.
- **Retries** only for LLM outages (1 min, 2 min, then fail); a bad bill fails at once.
  A 15-minute lease hands a claim to another worker if its worker dies.
- **Privacy:** the bill is deleted when the claim finishes or fails; reports contain no
  patient name or bill text; the API container never receives the LLM key.

| Area | Tools |
|---|---|
| AI | Groq `gpt-oss-120b`, fastembed `bge-small-en-v1.5`, cross-encoder `ms-marco-MiniLM-L-6-v2`, BM25, RRF, Tesseract |
| Backend | Python 3.11, FastAPI, Pydantic v2, SQLAlchemy 2.0, PostgreSQL 16 |
| Ops | Docker Compose, GitHub Actions (tests on real PostgreSQL, quality gate, image secret check) |
| Quality | pytest (169 tests, fake LLM so no API key needed), held-out evaluation scripts |

No LangChain: a thin LLM client of our own, so every retry, token and prompt is visible.

## Results (held-out data)

Measured on **synthetic bills 21–50**, which were never used for tuning (all choices were made on
bills 1–20). Bills come in 3 layouts and about a third are noisy scans; the generator writes the correct
answer for each, so every number below is checked automatically.

| What | Held-out result |
|---|---|
| Bills read fully correctly (every item, amount and total) | **90%** (digital 19/19, scanned 8/11) |
| Amounts read exactly | **100%** |
| Non-payable items found (F1, end to end) | **0.976** |
| Payout exact to the paisa | **82.8%** (digital 94.7%, scanned 60%); total error 1.03% of payout |
| Right policy clause found in the top 3 (17 held-out questions) | **0.941** (MRR 0.858) |
| Deductions explained with the right clause and a verified quote (bills 21–40, 132 deductions) | **98.5%**, 0% unsupported |
| Time per bill (Groq) | ~15 s median to read a bill; 35–40 s end to end with explanations |

Improvements were kept only if they helped on dev bills, for example:
- OCR image clean-up raised row recall on scans from 0.896 to 0.928.
- The cross-encoder reranker raised retrieval R@3 from 0.882 to 0.941.
- Requiring the quote to contain the rule's own numbers cut wrong-clause citations from 6.8% to under 1%.

A bed-days check flags the one bill whose ICU days were misread (74% of the held-out rupee error)
without ever changing numbers itself.

## Run it

Needs Python 3.11, [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) for scanned bills,
and a free [Groq API key](https://console.groq.com) in `.env` (copy `.env.example`).

**Locally**

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python scripts/generate_bills.py --n 50               # synthetic bills + answer keys
python -m pytest -q                                   # no API key needed
python scripts/extract_bill.py data/synthetic/bill_0021.pdf
uvicorn claimcheck.api:app                            # API docs at http://localhost:8000/docs
```

**With Docker Compose (API + workers + PostgreSQL)**

```bash
docker compose up --build -d                          # http://localhost:8000/docs
docker compose up -d --scale worker=2                 # more workers
curl -F "file=@data/synthetic/bill_0021.pdf" -F "sum_insured=300000" localhost:8000/claims
curl localhost:8000/claims/<claim_id>/report
docker compose down                                   # add -v to delete the database
```

**The demo**

The [online demo](https://huggingface.co/spaces/apurvaaaaa/claimcheck) is a static page (the
only free Hugging Face Space type): it shows the reports the real pipeline produced for 4 sample
bills (`scripts/precompute_demo.py`), unedited; all 4 payouts match the answer key. To run any
bill live, with upload, use the Gradio app locally:

```bash
docker build --target demo -t claimcheck-demo .
docker run -p 7860:7860 --env-file .env claimcheck-demo   # http://localhost:7860
python scripts/build_space.py                             # rebuild the static Space files
```

The live app caches results for sample bills and caps runs per day to protect the free LLM
quota. Uploads are deleted after each run.

**Evaluation**

```bash
python scripts/quality_gate.py                        # no LLM; what CI enforces
python scripts/evaluate_pipeline.py --start 20 --n 30 # held-out bills (uses Groq tokens)
```

Cited explanations need the policy wording parsed into clauses
(`python scripts/build_clauses.py <policy.pdf>`); the text stays in `data/private/`, is mounted
read-only into the worker and is never committed. Without it, reports use plain template reasons.

## Limitations (honest list)

- **Synthetic bills only.** Real hospital bills are messier; expect lower numbers. A real-bill
  test set is the next quality step.
- **Scanned bills are the weak spot:** 60% of held-out scanned bills get an exact payout
  (digital: 94.7%), mostly from missed or merged lines in OCR.
- **One policy:** Arogya Sanjeevani (New India wording). Disease sub-limits, pre/post
  hospitalisation and cumulative bonus are not modelled yet; the report lists these caveats.
- **Small test sets:** 30 held-out bills and 17 held-out questions (one question = 5.9 points).
- The CI matching gate catches serious breakage but not small drift (the synthetic item names
  are too clean); a harder set with typos and synonyms is planned.
- The extraction LLM is a hosted service: personal data is masked first, but the remaining bill
  text is sent to Groq.

## Repository map

```
claimcheck/   text_extract, ocr_clean, pii, llm, extract, match, payout, clauses,
              policy_search, citations, explain, report, pipeline, claims, db, api, worker
scripts/      generate_bills, build_clauses, evaluate_*, quality_gate
data/reference/  IRDAI non-payable lists (146 items), policy limits YAML, sources, test questions
tests/        169 tests (fake LLM and fake embedder; real PostgreSQL in CI)
```
