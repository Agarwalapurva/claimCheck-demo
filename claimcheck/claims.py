"""Claims: the record the API tracks, where records live, and how one claim is processed.

A claim moves  queued -> processing -> done | failed   (and back to queued for a retry).

Two stores share one interface:
  InMemoryStore  tests and one-process demos (lost on restart)
  SqlStore       PostgreSQL (or SQLite in tests), in claimcheck/db.py, used with the worker

The uploaded bill waits in the store until the claim is final, then it is wiped (done or
failed). The worker writes it to a temporary file only while the pipeline runs.

Retries: if the LLM service is unavailable (quota, network), the claim goes back to the
queue with a growing delay; after MAX_ATTEMPTS it fails. Bad bills fail at once.
"""
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Protocol

from claimcheck.extract import ExtractionError
from claimcheck.llm import LLMUnavailableError
from claimcheck.report import ClaimReport

QUEUED, PROCESSING, DONE, FAILED = "queued", "processing", "done", "failed"
MAX_ATTEMPTS = 3
RETRY_BASE_S = 60            # 1 min, then 2 min, ...
LEASE_S = 15 * 60            # a claim stuck in "processing" this long is taken again (worker died)

# What the user sees when processing fails: no stack traces, no bill content
ERRORS = {
    "extraction_failed": "The bill could not be read reliably. Try a clearer scan or the original PDF.",
    "service_unavailable": "The reading service is busy or unavailable. Please try again later.",
    "internal_error": "Something went wrong while processing this claim.",
}


def now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Claim:
    id: str
    sum_insured: float
    file_suffix: str
    status: str = QUEUED
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)
    attempts: int = 0
    retry_at: datetime | None = None      # not before this time (after a retryable failure)
    locked_at: datetime | None = None     # when a worker took it
    error_code: str | None = None
    report: ClaimReport | None = None


class ClaimStore(Protocol):
    def add(self, claim: Claim, upload: bytes) -> None: ...
    def get(self, claim_id: str) -> Claim | None: ...
    def upload(self, claim_id: str) -> bytes | None: ...
    def claim_next(self) -> Claim | None: ...           # take one due job and mark it processing
    def finish(self, claim_id: str, report: ClaimReport) -> None: ...      # done + wipe upload
    def fail(self, claim_id: str, error_code: str) -> None: ...            # failed + wipe upload
    def retry_later(self, claim_id: str, delay_s: float) -> None: ...      # back to queued


class InMemoryStore:
    def __init__(self):
        self._claims: dict[str, Claim] = {}
        self._uploads: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def add(self, claim: Claim, upload: bytes) -> None:
        with self._lock:
            self._claims[claim.id], self._uploads[claim.id] = claim, upload

    def get(self, claim_id: str) -> Claim | None:
        with self._lock:
            return self._claims.get(claim_id)

    def upload(self, claim_id: str) -> bytes | None:
        with self._lock:
            return self._uploads.get(claim_id)

    def claim_next(self) -> Claim | None:
        with self._lock:
            t = now()
            due = [c for c in self._claims.values()
                   if (c.status == QUEUED and (c.retry_at is None or c.retry_at <= t))
                   or (c.status == PROCESSING and c.locked_at and c.locked_at <= t - timedelta(seconds=LEASE_S))]
            if not due:
                return None
            c = min(due, key=lambda x: x.created_at)
            c.status, c.locked_at, c.attempts, c.updated_at = PROCESSING, t, c.attempts + 1, t
            return c

    def _set(self, claim_id: str, **fields) -> None:
        with self._lock:
            c = self._claims[claim_id]
            for k, v in fields.items():
                setattr(c, k, v)
            c.updated_at = now()

    def finish(self, claim_id: str, report: ClaimReport) -> None:
        self._set(claim_id, status=DONE, report=report, locked_at=None)
        self._uploads.pop(claim_id, None)

    def fail(self, claim_id: str, error_code: str) -> None:
        self._set(claim_id, status=FAILED, error_code=error_code, locked_at=None)
        self._uploads.pop(claim_id, None)

    def retry_later(self, claim_id: str, delay_s: float) -> None:
        self._set(claim_id, status=QUEUED, locked_at=None, retry_at=now() + timedelta(seconds=delay_s))


def new_claim_id() -> str:
    return uuid.uuid4().hex  # random, so claim IDs cannot be guessed from one another


# A processor turns (file, sum insured) into a report. The real one runs the whole
# pipeline; tests pass a fake one.
Processor = Callable[[Path, float], ClaimReport]


def handle(store: ClaimStore, claim: Claim, processor: Processor) -> str:
    """Process one claim already marked 'processing'. Returns the new status.
    The bill exists on disk only inside this function."""
    data = store.upload(claim.id)
    if data is None:                       # already wiped: nothing to do
        store.fail(claim.id, "internal_error")
        return FAILED
    with tempfile.TemporaryDirectory(prefix="claimcheck_") as tmp:
        path = Path(tmp) / f"bill{claim.file_suffix}"
        path.write_bytes(data)
        try:
            report = processor(path, claim.sum_insured)
        except ExtractionError:
            store.fail(claim.id, "extraction_failed")
            return FAILED
        except LLMUnavailableError:
            if claim.attempts >= MAX_ATTEMPTS:
                store.fail(claim.id, "service_unavailable")
                return FAILED
            store.retry_later(claim.id, RETRY_BASE_S * 2 ** (claim.attempts - 1))
            return QUEUED
        except Exception:
            store.fail(claim.id, "internal_error")
            return FAILED
    store.finish(claim.id, report)
    return DONE


def process_next(store: ClaimStore, processor: Processor) -> str | None:
    """Take one due claim and process it. Returns its new status, or None if none was due."""
    claim = store.claim_next()
    return handle(store, claim, processor) if claim else None


def real_processor(llm, matcher, explainer=None) -> Processor:
    """The production processor: file -> pipeline -> payout -> explanations -> report."""
    from claimcheck.pipeline import run_pipeline
    from claimcheck.report import build_report

    def run(path: Path, sum_insured: float) -> ClaimReport:
        start = time.perf_counter()
        result = run_pipeline(path, llm, matcher, sum_insured=sum_insured)
        explanations = explainer.explain(result.extraction.bill, result.payout) if explainer else None
        return build_report(result, result.payout, explanations, (time.perf_counter() - start) * 1000)

    return run
