"""HTTP API (FastAPI).

  POST /claims                 upload a bill (PDF/PNG/JPG) + sum insured -> 202 {claim_id}
  GET  /claims/{id}            status: queued | processing | done | failed
  GET  /claims/{id}/report     the report once done (409 while still working)
  GET  /health                 liveness check

Processing is slow (OCR + LLM, ~15 s), so POST returns at once. Two modes:
  * DATABASE_URL set (production): the API only stores the claim; separate workers
    (python -m claimcheck.worker) take it from the PostgreSQL queue.
  * no DATABASE_URL (local demo): in-memory store, processed in a background task.
Run locally:  uvicorn claimcheck.api:app --reload      (docs at /docs)
"""
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from claimcheck.claims import (DONE, ERRORS, Claim, ClaimStore, InMemoryStore, Processor, new_claim_id,
                               process_next)
from claimcheck.payout import load_policy
from claimcheck.report import ClaimReport

ALLOWED = {".pdf", ".png", ".jpg", ".jpeg"}
MAX_BYTES = 10 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[1]


class ClaimCreated(BaseModel):
    claim_id: str
    status: str
    status_url: str
    report_url: str


class ClaimStatus(BaseModel):
    claim_id: str
    status: str
    created_at: datetime
    updated_at: datetime
    attempts: int
    error: str | None = None


@dataclass
class Services:
    store: ClaimStore
    processor: Processor | None   # None = the API does not process (workers do)

    @property
    def inline(self) -> bool:
        return self.processor is not None


def create_app(services: Services) -> FastAPI:
    app = FastAPI(title="ClaimCheck", version="0.2.0",
                  description="Estimate what an Arogya Sanjeevani policy pays for a hospital bill. "
                              "Estimate only, not a claim decision.")
    si_range = load_policy()["sum_insured"]

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": "inline" if services.inline else "queue"}

    @app.post("/claims", status_code=202, response_model=ClaimCreated)
    def create_claim(background: BackgroundTasks, file: UploadFile = File(...),
                     sum_insured: int = Form(...)):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED:
            raise HTTPException(415, f"Unsupported file type {suffix or '(none)'}; use PDF, PNG or JPG.")
        if not si_range["min"] <= sum_insured <= si_range["max"]:
            raise HTTPException(422, f"sum_insured must be between {si_range['min']} and {si_range['max']}.")
        data = file.file.read(MAX_BYTES + 1)     # read at most one byte past the limit
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "File is larger than 10 MB.")
        claim_id = new_claim_id()
        services.store.add(Claim(id=claim_id, sum_insured=sum_insured, file_suffix=suffix), upload=data)
        if services.inline:
            background.add_task(process_next, services.store, services.processor)
        return ClaimCreated(claim_id=claim_id, status="queued", status_url=f"/claims/{claim_id}",
                            report_url=f"/claims/{claim_id}/report")

    def _get(claim_id: str) -> Claim:
        claim = services.store.get(claim_id)
        if claim is None:
            raise HTTPException(404, "Claim not found.")
        return claim

    @app.get("/claims/{claim_id}", response_model=ClaimStatus)
    def claim_status(claim_id: str):
        c = _get(claim_id)
        return ClaimStatus(claim_id=c.id, status=c.status, created_at=c.created_at, updated_at=c.updated_at,
                           attempts=c.attempts, error=ERRORS.get(c.error_code) if c.error_code else None)

    @app.get("/claims/{claim_id}/report", response_model=ClaimReport)
    def claim_report(claim_id: str):
        c = _get(claim_id)
        if c.status != DONE:
            raise HTTPException(409, f"Report not ready: claim is {c.status}.")
        return c.report

    return app


def build_processor() -> Processor:
    """Real components: Groq LLM, BM25 + embedding matcher, explainer if clauses exist."""
    from claimcheck.claims import real_processor
    from claimcheck.llm import get_client
    from claimcheck.match import FastEmbedder, Matcher

    embedder = FastEmbedder()
    matcher = Matcher(ROOT / "data" / "reference" / "irdai_non_payable_items.csv", embedder)
    llm = get_client("groq")
    explainer = None
    clauses_file = Path(os.environ.get("CLAUSES_FILE",
                                       ROOT / "data" / "private" / "clauses" / "arogya_sanjeevani_new_india.json"))
    if clauses_file.exists():  # policy text is private; without it reports use template sentences
        from claimcheck.clauses import load_clauses
        from claimcheck.explain import Explainer
        from claimcheck.policy_search import ClauseSearcher, FastReranker
        clauses = load_clauses(clauses_file)
        explainer = Explainer(clauses, ClauseSearcher(clauses, embedder, reranker=FastReranker()), llm)
    return real_processor(llm, matcher, explainer)


def default_services(for_worker: bool = False) -> Services:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    url = os.environ.get("DATABASE_URL")
    if url:
        from claimcheck.db import SqlStore
        # Queue mode: the API stays light (no models); workers build the processor.
        return Services(store=SqlStore(url), processor=build_processor() if for_worker else None)
    return Services(store=InMemoryStore(), processor=build_processor())


def __getattr__(name: str):
    """`uvicorn claimcheck.api:app` builds the real app lazily, so importing this module
    in tests does not load models or need an API key."""
    if name == "app":
        global app
        app = create_app(default_services())
        return app
    raise AttributeError(name)
