"""Tests for text extraction, PII masking and LLM extraction.

The LLM is replaced by FakeLLM, so these tests are free, fast and run in CI without
an API key. We test OUR logic (validation, retries), not the model.
"""
import json
import random

import pytest
from faker import Faker

from claimcheck.extract import MAX_ATTEMPTS, ExtractionError, extract_bill
from claimcheck.llm import LLMResponse
from claimcheck.pii import mask_pii
from claimcheck.pipeline import run_pipeline
from claimcheck.text_extract import extract_text
from scripts.generate_bills import load_non_payable, make_bill, write_pdf
from tests.test_generator import ROOT


class FakeLLM:
    """Returns pre-set replies in order and records what it was asked."""

    def __init__(self, replies: list[str]):
        self.replies, self.prompts = list(replies), []

    def complete_json(self, system: str, user: str) -> LLMResponse:
        self.prompts.append(user)
        return LLMResponse(text=self.replies.pop(0), model="fake", input_tokens=100,
                           output_tokens=50, latency_ms=5)


@pytest.fixture
def bill():
    Faker.seed(3)
    nonpay = load_non_payable(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")
    return make_bill(1, random.Random(3), Faker("en_IN"), nonpay)


def truth_json(bill) -> str:
    data = bill.model_dump(mode="json")
    for item in data["line_items"]:  # the LLM is not asked for these
        item.pop("payable_status"), item.pop("reference_item")
    return json.dumps(data)


# ---------- PII masking ----------

def test_masks_phone_aadhaar_pan_email_and_name():
    text = ("Patient: Ravi Kumar   Age: 45\nMobile +91 9876543210\n"
            "Aadhaar 1234 5678 9012  PAN ABCDE1234F  mail ravi@example.com")
    out = mask_pii(text)
    for secret in ["Ravi Kumar", "9876543210", "1234 5678 9012", "ABCDE1234F", "ravi@example.com"]:
        assert secret not in out.text
    assert out.counts == {"EMAIL": 1, "PAN": 1, "AADHAAR": 1, "PHONE": 1, "NAME": 1}


def test_does_not_mask_amounts():
    text = "Room Rent 2 13,910.00 27,820.00\nGross Total 102,600.00\nCT Scan 4500.00"
    assert mask_pii(text).text == text


# ---------- text extraction ----------

def test_reads_text_from_digital_pdf(bill, tmp_path):
    pdf = tmp_path / "bill.pdf"
    write_pdf(bill, pdf)
    out = extract_text(pdf)
    assert out.ocr_pages == 0
    assert bill.line_items[0].description in out.text


def test_rejects_unsupported_file(tmp_path):
    f = tmp_path / "bill.docx"
    f.write_text("x")
    with pytest.raises(ValueError):
        extract_text(f)


# ---------- LLM extraction ----------

def test_valid_reply_on_first_attempt(bill):
    result = extract_bill("bill text", FakeLLM([truth_json(bill)]))
    assert result.attempts == 1
    assert len(result.bill.line_items) == len(bill.line_items)
    assert result.total_tokens == 150


def test_retries_after_invalid_json_and_sends_error_back(bill):
    llm = FakeLLM(["not json", truth_json(bill)])
    result = extract_bill("bill text", llm)
    assert result.attempts == 2
    assert "previous JSON was invalid" in llm.prompts[1]


def test_retries_when_maths_does_not_add_up(bill):
    bad = json.loads(truth_json(bill))
    bad["gross_total"] += 5000  # wrong total -> schema validator must reject it
    result = extract_bill("bill text", FakeLLM([json.dumps(bad), truth_json(bill)]))
    assert result.attempts == 2


def test_gives_up_after_max_attempts():
    with pytest.raises(ExtractionError):
        extract_bill("bill text", FakeLLM(["{}"] * MAX_ATTEMPTS))


def test_full_pipeline_masks_name_before_llm(bill, tmp_path):
    pdf = tmp_path / "bill.pdf"
    write_pdf(bill, pdf)
    llm = FakeLLM([truth_json(bill)])
    result = run_pipeline(pdf, llm)
    assert bill.patient_name not in llm.prompts[0]  # the LLM never saw the real name
    assert result.pii_masked.get("NAME") == 1
