"""Bed-days check: room + ICU quantities must match the stay. On a mismatch the LLM gets ONE
re-read; a still-wrong reading is kept with a warning. The code never edits a number."""
import json
import random

import pytest
from faker import Faker

from claimcheck.extract import bed_days_issue, extract_bill
from scripts.generate_bills import load_non_payable, make_bill
from tests.test_generator import ROOT
from tests.test_weekend2 import FakeLLM

NONPAY = load_non_payable(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")


@pytest.fixture
def bill():
    for seed in range(50):  # first generated bill with a ward stay of 3+ days
        Faker.seed(seed)
        b = make_bill(1, random.Random(seed), Faker("en_IN"), NONPAY)
        if next(li for li in b.line_items if li.category.value == "room").quantity >= 3:
            return b
    raise AssertionError("no multi-day bill found")


def misread(bill) -> str:
    """Like held-out bill 22: '3 days x 13,490' read as '1 x 40,470' (same amount, passes arithmetic)."""
    d = json.loads(bill.model_dump_json())
    room = next(li for li in d["line_items"] if li["category"] == "room")
    room["quantity"], room["rate"] = 1.0, room["amount"]
    return json.dumps(d)


def test_correct_bill_passes_and_plus_one_day_is_allowed(bill):
    assert bed_days_issue(bill) is None
    room = next(li for li in bill.line_items if li.category.value == "room")
    room.quantity, room.amount = room.quantity + 1, room.amount + room.rate  # admission + discharge day
    assert bed_days_issue(bill) is None


def test_misread_days_trigger_exactly_one_reread_that_can_fix_it(bill):
    llm = FakeLLM([misread(bill), bill.model_dump_json()])
    r = extract_bill("bill text", llm)
    assert len(llm.prompts) == 2 and "Re-check the quantity (days)" in llm.prompts[1]
    assert r.days_rechecked and r.warnings == []
    assert r.bill.model_dump() == bill.model_dump()          # the re-read (correct) is used


def test_persistent_mismatch_keeps_numbers_and_warns(bill):
    llm = FakeLLM([misread(bill), misread(bill)])
    r = extract_bill("bill text", llm)
    assert len(llm.prompts) == 2                              # only one re-read, no loop
    room = next(li for li in r.bill.line_items if li.category.value == "room")
    assert room.quantity == 1.0                               # NOT auto-corrected by the code
    assert len(r.warnings) == 1 and "Check room/ICU days" in r.warnings[0]


def test_invalid_reread_falls_back_to_first_reading_with_warning(bill):
    r = extract_bill("bill text", FakeLLM([misread(bill), "not json"]))
    assert r.warnings and r.days_rechecked


def test_check_can_be_switched_off(bill):
    llm = FakeLLM([misread(bill)])
    r = extract_bill("bill text", llm, check_days=False)
    assert len(llm.prompts) == 1 and r.warnings == []


def test_day_care_bill_without_room_lines_is_not_checked(bill):
    bill.line_items = [li for li in bill.line_items if li.category.value not in ("room", "icu")]
    assert bed_days_issue(bill) is None
