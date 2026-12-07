"""PostgreSQL claim store, which is also the job queue (no Redis needed).

A worker takes the next job with one short transaction:

    SELECT id FROM claims
    WHERE (status = 'queued' AND (retry_at IS NULL OR retry_at <= now))
       OR (status = 'processing' AND locked_at <= now - lease)      -- its worker died
    ORDER BY created_at LIMIT 1
    FOR UPDATE SKIP LOCKED;          -- rows another worker is taking right now are skipped
    UPDATE claims SET status = 'processing', locked_at = now, attempts = attempts + 1 ...

SKIP LOCKED is what makes several workers safe: two workers can never take the same claim,
and neither waits for the other. SQLite (used in tests) ignores the lock clause, which is
fine for one worker; the multi-worker test runs only against real PostgreSQL.
"""
from datetime import timedelta

from sqlalchemy import (Column, DateTime, Float, Integer, LargeBinary, MetaData, String, Table, Text,
                        and_, create_engine, or_, select, update)

from claimcheck import claims as claims_mod
from claimcheck.claims import DONE, FAILED, PROCESSING, QUEUED, Claim, now
from claimcheck.report import ClaimReport

metadata = MetaData()
claims = Table(
    "claims", metadata,
    Column("id", String(32), primary_key=True),
    Column("status", String(16), nullable=False, index=True),
    Column("sum_insured", Float, nullable=False),
    Column("file_suffix", String(8), nullable=False),
    Column("upload", LargeBinary, nullable=True),      # the bill; wiped when the claim is final
    Column("attempts", Integer, nullable=False, default=0),
    Column("retry_at", DateTime(timezone=True)),
    Column("locked_at", DateTime(timezone=True)),
    Column("error_code", String(32)),
    Column("report_json", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)


def _aware(dt):
    """SQLite returns naive datetimes; treat them as UTC like PostgreSQL does."""
    from datetime import timezone
    return dt.replace(tzinfo=timezone.utc) if dt is not None and dt.tzinfo is None else dt


class SqlStore:
    def __init__(self, url: str):
        self.engine = create_engine(url, pool_pre_ping=True)
        metadata.create_all(self.engine)     # simple start; a migration tool (Alembic) later

    def _claim(self, row) -> Claim:
        return Claim(id=row.id, sum_insured=row.sum_insured, file_suffix=row.file_suffix, status=row.status,
                     created_at=_aware(row.created_at), updated_at=_aware(row.updated_at),
                     attempts=row.attempts, retry_at=_aware(row.retry_at), locked_at=_aware(row.locked_at),
                     error_code=row.error_code,
                     report=ClaimReport.model_validate_json(row.report_json) if row.report_json else None)

    def add(self, claim: Claim, upload: bytes) -> None:
        with self.engine.begin() as con:
            con.execute(claims.insert().values(
                id=claim.id, status=claim.status, sum_insured=claim.sum_insured, file_suffix=claim.file_suffix,
                upload=upload, attempts=0, created_at=claim.created_at, updated_at=claim.updated_at))

    def get(self, claim_id: str) -> Claim | None:
        with self.engine.connect() as con:
            row = con.execute(select(claims).where(claims.c.id == claim_id)).first()
        return self._claim(row) if row else None

    def upload(self, claim_id: str) -> bytes | None:
        with self.engine.connect() as con:
            return con.execute(select(claims.c.upload).where(claims.c.id == claim_id)).scalar()

    def claim_next(self) -> Claim | None:
        t = now()
        due = or_(and_(claims.c.status == QUEUED, or_(claims.c.retry_at.is_(None), claims.c.retry_at <= t)),
                  and_(claims.c.status == PROCESSING, claims.c.locked_at <= t - timedelta(seconds=claims_mod.LEASE_S)))
        with self.engine.begin() as con:     # one transaction: find + lock + mark
            claim_id = con.execute(select(claims.c.id).where(due).order_by(claims.c.created_at).limit(1)
                                   .with_for_update(skip_locked=True)).scalar()
            if claim_id is None:
                return None
            con.execute(update(claims).where(claims.c.id == claim_id).values(
                status=PROCESSING, locked_at=t, attempts=claims.c.attempts + 1, updated_at=t))
        return self.get(claim_id)

    def _set(self, claim_id: str, **values) -> None:
        with self.engine.begin() as con:
            con.execute(update(claims).where(claims.c.id == claim_id).values(updated_at=now(), **values))

    def finish(self, claim_id: str, report: ClaimReport) -> None:
        self._set(claim_id, status=DONE, report_json=report.model_dump_json(), upload=None, locked_at=None)

    def fail(self, claim_id: str, error_code: str) -> None:
        self._set(claim_id, status=FAILED, error_code=error_code, upload=None, locked_at=None)

    def retry_later(self, claim_id: str, delay_s: float) -> None:
        self._set(claim_id, status=QUEUED, locked_at=None, retry_at=now() + timedelta(seconds=delay_s))
