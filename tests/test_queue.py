"""Job queue tests, run against BOTH stores (in-memory and SQL on SQLite) so they behave alike.
The multi-worker test needs real PostgreSQL: set TEST_DATABASE_URL to run it."""
import os
import threading
from decimal import Decimal

import pytest

from claimcheck import claims as C
from claimcheck.claims import Claim, InMemoryStore, process_next
from claimcheck.db import SqlStore
from claimcheck.extract import ExtractionError
from claimcheck.llm import LLMUnavailableError
from claimcheck.worker import run
from tests.test_api import tiny_report


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    return InMemoryStore() if request.param == "memory" else SqlStore(f"sqlite:///{tmp_path / 'q.db'}")


def add(store, n=1):
    ids = []
    for i in range(n):
        cid = C.new_claim_id()
        store.add(Claim(id=cid, sum_insured=300000, file_suffix=".pdf"), upload=f"bill {i}".encode())
        ids.append(cid)
    return ids


def test_oldest_claim_first_and_empty_queue(store):
    first, second = add(store, 2)
    assert store.claim_next().id == first
    assert store.claim_next().id == second
    assert store.claim_next() is None                     # both are now "processing"


def test_success_stores_report_and_wipes_upload(store):
    [cid] = add(store)
    assert process_next(store, lambda path, si: tiny_report()) == "done"
    c = store.get(cid)
    assert c.status == "done" and c.report.disclaimer.startswith("Estimate only") and c.attempts == 1
    assert store.upload(cid) is None


def test_unreadable_bill_fails_at_once_without_retry(store):
    [cid] = add(store)
    def bad(path, si):
        raise ExtractionError("x")
    assert process_next(store, bad) == "failed"
    assert store.get(cid).error_code == "extraction_failed" and store.upload(cid) is None
    assert store.claim_next() is None


def test_service_outage_is_retried_with_delay_then_fails(store, monkeypatch):
    [cid] = add(store)
    def down(path, si):
        raise LLMUnavailableError("quota")
    assert process_next(store, down) == "queued"           # attempt 1 -> back in the queue
    assert store.get(cid).retry_at is not None
    assert store.upload(cid) is not None                   # bill kept: it is needed for the retry
    assert store.claim_next() is None                      # not due yet (1 minute delay)
    monkeypatch.setattr(C, "RETRY_BASE_S", 0)              # make retries due immediately
    store.retry_later(cid, 0)
    assert process_next(store, down) == "queued"           # attempt 2
    assert process_next(store, down) == "failed"           # attempt 3 = MAX_ATTEMPTS
    assert store.get(cid).error_code == "service_unavailable" and store.upload(cid) is None


def test_claim_of_a_dead_worker_is_taken_again_after_the_lease(store, monkeypatch):
    [cid] = add(store)
    assert store.claim_next().id == cid                    # worker 1 takes it ... and dies
    assert store.claim_next() is None                      # still leased
    monkeypatch.setattr(C, "LEASE_S", 0)
    again = store.claim_next()
    assert again.id == cid and again.attempts == 2         # worker 2 takes it over


def test_worker_loop_processes_everything_then_stops(store):
    ids = add(store, 3)
    processed = []
    n = run(store, lambda p, s: processed.append(p.read_bytes()) or tiny_report(), idle_sleep_s=0,
            stop=lambda: len(processed) >= 3)
    assert n == 3 and processed == [b"bill 0", b"bill 1", b"bill 2"]   # oldest first
    assert all(store.get(i).status == "done" for i in ids)


@pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="needs PostgreSQL (TEST_DATABASE_URL)")
def test_two_workers_never_take_the_same_claim():
    store = SqlStore(os.environ["TEST_DATABASE_URL"])
    ids = set(add(store, 40))
    taken, lock = [], threading.Lock()

    def worker():
        while (c := store.claim_next()) is not None:
            if c.id in ids:
                with lock:
                    taken.append(c.id)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert sorted(taken) == sorted(ids)                    # every claim taken exactly once
