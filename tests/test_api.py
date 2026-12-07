"""API tests: FastAPI TestClient (no server, no network). In inline mode background tasks
run right after each response, so a claim is processed by the next request."""
import random
from decimal import Decimal

import pytest
from faker import Faker
from fastapi.testclient import TestClient

from claimcheck.api import MAX_BYTES, Services, create_app
from claimcheck.claims import InMemoryStore, process_next, real_processor
from claimcheck.db import SqlStore
from claimcheck.extract import ExtractionError
from claimcheck.match import Matcher
from claimcheck.report import ClaimReport, Processing
from scripts.generate_bills import load_non_payable, make_bill, write_pdf
from tests.test_generator import ROOT
from tests.test_weekend2 import FakeLLM, truth_json

REF = ROOT / "data" / "reference" / "irdai_non_payable_items.csv"


def tiny_report() -> ClaimReport:
    z = Decimal(0)
    return ClaimReport(sum_insured=Decimal(300000), billed=z, estimated_payout=z, you_pay=z, lines=[],
                       deductions=[], deductions_by_reason={}, warnings=[], caveats=[],
                       processing=Processing(pages=1, ocr_pages=0, llm_attempts=1, tokens=0, latency_ms=1))


def client_with(processor, store=None):
    services = Services(store=store or InMemoryStore(), processor=processor)
    return TestClient(create_app(services)), services


def upload(client, name="bill.pdf", content=b"%PDF-1.4 fake", sum_insured=300000):
    return client.post("/claims", files={"file": (name, content, "application/pdf")},
                       data={"sum_insured": str(sum_insured)})


def test_upload_then_status_then_report():
    seen = []
    client, services = client_with(lambda path, si: seen.append((path.read_bytes(), si)) or tiny_report())
    r = upload(client)
    assert r.status_code == 202
    claim_id = r.json()["claim_id"]
    assert len(claim_id) == 32 and r.json()["report_url"] == f"/claims/{claim_id}/report"
    assert seen == [(b"%PDF-1.4 fake", 300000)]                       # processor got the uploaded bytes
    assert client.get(f"/claims/{claim_id}").json()["status"] == "done"
    assert client.get(f"/claims/{claim_id}/report").json()["disclaimer"].startswith("Estimate only")
    assert services.store.upload(claim_id) is None                     # bill wiped after processing


def test_upload_is_wiped_even_when_processing_fails():
    def broken(path, si):
        raise ExtractionError("items do not add up", last_reply="{...}")
    client, services = client_with(broken)
    claim_id = upload(client).json()["claim_id"]
    status = client.get(f"/claims/{claim_id}").json()
    assert status["status"] == "failed" and "could not be read" in status["error"]
    assert "items do not add up" not in str(status)                    # internal details not leaked
    assert services.store.upload(claim_id) is None
    assert client.get(f"/claims/{claim_id}/report").status_code == 409


@pytest.mark.parametrize("name, si, code", [
    ("bill.docx", 300000, 415),       # unsupported file type
    ("bill.pdf", 10000, 422),         # sum insured below the policy minimum (from the YAML)
    ("bill.pdf", 5000000, 422),       # above the maximum
])
def test_bad_uploads_are_rejected(name, si, code):
    client, services = client_with(lambda p, s: tiny_report())
    assert upload(client, name=name, sum_insured=si).status_code == code
    assert services.store.claim_next() is None                        # nothing was stored


def test_too_large_file_is_rejected_without_keeping_it():
    client, services = client_with(lambda p, s: tiny_report())
    assert upload(client, content=b"x" * (MAX_BYTES + 1)).status_code == 413
    assert services.store.claim_next() is None


def test_unknown_claim_is_404():
    client, _ = client_with(lambda p, s: tiny_report())
    assert client.get("/claims/nope").status_code == 404
    assert client.get("/claims/nope/report").status_code == 404


def test_queue_mode_api_only_stores_and_worker_processes(tmp_path):
    """Production shape: API with a SQL store and no processor; a worker step does the work."""
    store = SqlStore(f"sqlite:///{tmp_path / 'claims.db'}")
    client, _ = client_with(None, store)
    assert client.get("/health").json()["mode"] == "queue"
    claim_id = upload(client).json()["claim_id"]
    assert client.get(f"/claims/{claim_id}").json()["status"] == "queued"   # API did not process it
    assert process_next(store, lambda p, s: tiny_report()) == "done"          # the worker's job
    assert client.get(f"/claims/{claim_id}/report").status_code == 200
    assert store.upload(claim_id) is None


def test_end_to_end_with_real_pipeline_and_fake_llm(tmp_path):
    """Real pipeline + matcher + payout + template explanations; only the LLM is fake."""
    Faker.seed(6)
    bill = make_bill(1, random.Random(6), Faker("en_IN"), load_non_payable(REF))
    pdf = tmp_path / "b.pdf"
    write_pdf(bill, pdf)
    client, _ = client_with(real_processor(FakeLLM([truth_json(bill)]), Matcher(REF)))
    claim_id = upload(client, content=pdf.read_bytes(), sum_insured=200000).json()["claim_id"]
    report = client.get(f"/claims/{claim_id}/report").json()
    paid, owes = Decimal(report["estimated_payout"]), Decimal(report["you_pay"])
    assert paid + owes == Decimal(report["billed"])
    assert sum(Decimal(d["amount"]) for d in report["deductions"]) == owes   # every rupee explained
    assert all(d["cited"] == "Not found in policy wording" for d in report["deductions"])  # no clauses given
    assert bill.patient_name not in str(report)                            # no patient name in the report
