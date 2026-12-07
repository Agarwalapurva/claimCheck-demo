"""Background worker: takes queued claims from PostgreSQL and processes them.

Run:  DATABASE_URL=postgresql+psycopg://... python -m claimcheck.worker
Several workers can run at once (FOR UPDATE SKIP LOCKED keeps them apart). Ctrl+C stops
after the current claim. The API only stores claims; it never runs the pipeline itself.
"""
import logging
import os
import signal
import time

from claimcheck.claims import Processor, process_next

log = logging.getLogger("claimcheck.worker")


def run(store, processor: Processor, idle_sleep_s: float = 2.0, stop=lambda: False) -> int:
    """Process claims until stop() is true. Returns how many were handled."""
    handled = 0
    while not stop():
        status = process_next(store, processor)
        if status is None:
            time.sleep(idle_sleep_s)      # queue empty: wait a little before asking again
            continue
        handled += 1
        log.info("claim handled -> %s", status)   # no claim content in logs
    return handled


def main() -> None:
    from dotenv import load_dotenv

    from claimcheck.api import ROOT, default_services
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("Set DATABASE_URL (the worker needs the shared PostgreSQL queue).")
    services = default_services(for_worker=True)   # same store as the API, plus the processor
    stopping = []
    signal.signal(signal.SIGINT, lambda *_: stopping.append(True))
    signal.signal(signal.SIGTERM, lambda *_: stopping.append(True))
    log.info("worker started")
    run(services.store, services.processor, stop=lambda: bool(stopping))
    log.info("worker stopped")


if __name__ == "__main__":
    main()
