"""Payout engine tests. Every expected number is worked out by hand in the comments,
so a reader can check the policy maths without running the code."""
import copy
import random
from datetime import date, timedelta
from decimal import Decimal

import pytest
from faker import Faker

from claimcheck.payout import compute_payout, load_policy
from claimcheck.schemas import Bill, ItemCategory, LineItem, PayableStatus
from scripts.generate_bills import load_non_payable, make_bill
from tests.test_generator import ROOT

C, S = ItemCategory, PayableStatus
D = Decimal


def line(desc, cat, qty, rate, status=S.PAYABLE, ref=None):
    if cat == C.ROOM:
        status = S.SUBJECT_TO_LIMIT
    return LineItem(description=desc, category=cat, quantity=qty, rate=rate, amount=qty * rate,
                    payable_status=status, reference_item=ref)


def make(items, discount=0.0, days=None):
    gross = sum(i.amount for i in items)
    room = next((i for i in items if i.category == C.ROOM), None)
    days = days or (int(room.quantity) if room else 1)
    return Bill(bill_number="T1", hospital_name="H", patient_name="[NAME]",
                admission_date=date(2026, 1, 1), discharge_date=date(2026, 1, 1) + timedelta(days=days),
                room_type="Ward", room_rent_per_day=room.rate if room else 1.0, line_items=items,
                gross_total=gross, discount=discount, net_payable=gross - discount)


def test_room_above_limit_triggers_proportionate_deduction_except_pharmacy():
    # SI 3 lakh: limit = min(2% = 6,000, max 5,000) = 5,000/day for room + nursing TOGETHER.
    # Room 8,000 + nursing 1,000 = 9,000/day for 4 days -> cap 20,000 for both; ratio 5,000/9,000
    bill = make([line("Room Rent - Private", C.ROOM, 4, 8000),         # 32,000 x 20/36 = 17,777.78
                 line("Nursing Charges", C.NURSING, 4, 1000),          # 4,000 x 20/36 = 2,222.22
                 line("Consultant Visit", C.DOCTOR, 5, 1500),          # 7,500 x 0.5556 = 4,166.67
                 line("Inj. Ceftriaxone 1g", C.PHARMACY, 20, 100),     # 2,000 exempt -> 2,000
                 line("Gloves", C.CONSUMABLE, 1, 500, S.NON_PAYABLE, "gloves")])  # 0
    r = compute_payout(bill, 300000)
    assert r.eligible_room_per_day == D("5000.00") and round(r.proportion_ratio, 4) == D("0.5556")
    assert [i.admissible for i in r.items] == [D("17777.78"), D("2222.22"), D("4166.67"), D("2000.00"), D(0)]
    assert r.items[0].admissible + r.items[1].admissible == D("20000.00")  # room + nursing = cap
    assert r.admissible_total == D("26166.67")
    assert r.co_payment == D("1308.33")                  # 5% of 26,166.67 = 1,308.3335
    assert r.estimated_payout == D("24858.34")
    assert r.deductions_by_reason == {"Non-payable items": D("500.00"),
                                      "Room rent above limit": D("16000.00"),   # 36,000 - 20,000
                                      "Proportionate deduction": D("3333.33"),  # 7,500 - 4,166.67
                                      "Co-payment": D("1308.33")}
    assert sum(r.deductions_by_reason.values()) == r.patient_pays == D("21141.66")


def test_room_under_limit_but_room_plus_nursing_over():
    # SI 2 lakh: limit 4,000/day. Room 3,500 alone is fine, but + nursing 1,500 = 5,000/day
    bill = make([line("Room Rent - Semi-Private", C.ROOM, 2, 3500),    # 7,000 x 8/10 = 5,600
                 line("Nursing Charges", C.NURSING, 2, 1500),          # 3,000 x 8/10 = 2,400
                 line("CBC", C.INVESTIGATION, 1, 1000)])               # 1,000 x 0.8 = 800
    r = compute_payout(bill, 200000)
    assert r.proportion_ratio == D("0.8")                # 4,000 / 5,000
    assert [i.admissible for i in r.items] == [D("5600.00"), D("2400.00"), D("800.00")]
    assert "all inclusive" in r.items[1].reason


def test_room_plus_nursing_within_limit_nothing_cut():
    # SI 5 lakh: limit 5,000/day; 3,000 + 1,500 = 4,500/day
    r = compute_payout(make([line("Room Rent", C.ROOM, 3, 3000), line("Nursing Charges", C.NURSING, 3, 1500),
                             line("Doctor", C.DOCTOR, 1, 2000)]), 500000)
    assert r.proportion_ratio == 1
    assert all(i.admissible == i.billed for i in r.items)
    assert r.deductions_by_reason == {"Co-payment": D("775.00")}   # 5% of 15,500


def test_nursing_never_gets_the_proportionate_ratio_too():
    # Nursing is inside the cap; it must not ALSO be multiplied by the ratio (double deduction)
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 9000), line("Nursing Charges", C.NURSING, 1, 1000)]),
                       300000)
    assert r.proportion_ratio == D("0.5")                # 5,000 / 10,000
    assert r.items[1].admissible == D("500.00")          # 1,000 x 5/10 share of the cap, not x 0.5 again
    assert r.items[1].group == "Room rent above limit"
    assert "Proportionate deduction" not in r.deductions_by_reason


def test_icu_lines_stay_outside_the_room_nursing_group():
    # SI 1 lakh: ward limit 2,000/day, ICU limit 5,000/day. ICU 6,000 x 2; ward 1,500 + nursing 500
    r = compute_payout(make([line("ICU Charges", C.ROOM, 2, 6000),           # capped 10,000
                             line("Room Rent - General Ward", C.ROOM, 1, 1500),
                             line("Nursing Charges", C.NURSING, 1, 500)], days=3), 100000)
    assert r.proportion_ratio == 1                       # ward 1,500 + 500 = 2,000 = limit
    assert [i.admissible for i in r.items] == [D("10000.00"), D("1500.00"), D("500.00")]


def test_discount_is_compared_with_the_full_daily_limit():
    # Room 5,500/day with 10% discount -> actually charged 4,950/day, under the 5,000 limit
    r = compute_payout(make([line("Room Rent", C.ROOM, 2, 5500)], discount=1100), 500000)
    assert r.items[0].billed == D("9900.00") and r.items[0].admissible == D("9900.00")
    assert r.proportion_ratio == 1


def test_room_within_limit_only_copay():
    # SI 5 lakh: limit min(10,000, 5,000) = 5,000; rent 3,000 is fine -> ratio 1
    r = compute_payout(make([line("Room Rent - General Ward", C.ROOM, 2, 3000),
                             line("CBC", C.INVESTIGATION, 1, 1000)]), 500000)
    assert r.proportion_ratio == 1
    assert r.admissible_total == D("7000.00") and r.co_payment == D("350.00")
    assert r.estimated_payout == D("6650.00")
    assert r.deductions_by_reason == {"Co-payment": D("350.00")}


def test_one_day_stay_at_minimum_sum_insured():
    # SI 50,000: limit = 2% = 1,000/day. Rent 2,000 -> ratio 0.5
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 2000), line("Doctor", C.DOCTOR, 1, 1000)]), 50000)
    assert r.eligible_room_per_day == D("1000.00")
    assert [i.admissible for i in r.items] == [D("1000.00"), D("500.00")]
    assert r.estimated_payout == D("1425.00")           # 1,500 - 5% (75)


def test_bill_discount_is_shared_pro_rata():
    # gross 7,000, discount 700 -> every item at 90%: room 5,400, CBC 900
    r = compute_payout(make([line("Room Rent", C.ROOM, 2, 3000), line("CBC", C.INVESTIGATION, 1, 1000)],
                            discount=700), 500000)
    assert [i.billed for i in r.items] == [D("5400.00"), D("900.00")]
    assert r.discount == D("700.00") and r.net_billed == D("6300.00")
    assert r.estimated_payout == D("5985.00")            # 6,300 - 315
    assert "Bill discount" not in str(r.deductions_by_reason)  # nobody pays it, so not a deduction


def test_all_items_non_payable_pays_nothing():
    r = compute_payout(make([line("Gloves", C.CONSUMABLE, 1, 500, S.NON_PAYABLE, "gloves"),
                             line("Admission Kit", C.MISC, 1, 800, S.NON_PAYABLE, "admission kit")]), 300000)
    assert r.estimated_payout == 0 and r.co_payment == 0
    assert r.patient_pays == D("1300.00")


def test_icu_uses_its_own_limit_and_does_not_set_the_ratio():
    # SI 1 lakh: room limit 2,000/day, ICU limit min(5,000, 10,000) = 5,000/day
    r = compute_payout(make([line("ICU Charges", C.ROOM, 2, 8000),          # 5,000 x 2 = 10,000
                             line("Room Rent - General Ward", C.ROOM, 1, 2000),  # within limit
                             line("Doctor", C.DOCTOR, 1, 3000)], days=3), 100000)   # ratio 1 -> 3,000
    assert r.eligible_icu_per_day == D("5000.00") and r.proportion_ratio == 1
    assert [i.admissible for i in r.items] == [D("10000.00"), D("2000.00"), D("3000.00")]
    assert r.items[0].group == "ICU above limit"
    assert r.estimated_payout == D("14250.00")           # 15,000 - 750


def test_payout_capped_at_sum_insured():
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 1000),
                             line("Surgery", C.PROCEDURE, 1, 100000)]), 50000)
    assert r.admissible_total == D("101000.00")          # after co-pay: 95,950
    assert r.estimated_payout == D("50000.00") and r.sum_insured_cap == D("45950.00")
    assert r.deductions_by_reason["Above sum insured"] == D("45950.00")


def test_maximum_sum_insured_hits_absolute_cap():
    # SI 10 lakh: 2% = 20,000 but the cap is 5,000/day
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 5000)]), 1000000)
    assert r.eligible_room_per_day == D("5000.00") and r.proportion_ratio == 1


def test_limits_come_from_the_policy_file_not_the_code():
    policy = copy.deepcopy(load_policy())
    policy["co_payment_pct"] = 10
    policy["proportionate_deduction"]["exempt_categories"] = []
    bill = make([line("Room Rent", C.ROOM, 1, 2000), line("Tablets", C.PHARMACY, 1, 1000)])
    r = compute_payout(bill, 50000, policy)
    assert r.items[1].admissible == D("500.00")          # pharmacy no longer exempt -> x 0.5
    assert r.co_payment == D("150.00")                   # 10% of 1,500


def test_invalid_inputs_are_rejected():
    bill = make([line("Room Rent", C.ROOM, 1, 2000)])
    with pytest.raises(ValueError, match="outside"):
        compute_payout(bill, 10000)
    bill.line_items[0].payable_status = None
    with pytest.raises(ValueError, match="matcher"):
        compute_payout(bill, 300000)


def test_deductions_always_add_up_on_generated_bills():
    """Invariant on 30 random synthetic bills: payout + deductions == what the patient owes."""
    nonpay = load_non_payable(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")
    Faker.seed(11)
    fake, rng = Faker("en_IN"), random.Random(11)
    for i in range(30):
        bill = make_bill(i, rng, fake, nonpay)
        r = compute_payout(bill, rng.choice([50000, 200000, 500000, 1000000]))
        assert r.estimated_payout + sum(r.deductions_by_reason.values()) == r.net_billed
        assert 0 <= r.estimated_payout <= r.sum_insured
        assert all(0 <= it.admissible <= it.billed for it in r.items)


def test_pipeline_returns_payout_when_sum_insured_given(tmp_path):
    """File -> fake LLM -> real matcher (BM25 only) -> payout, end to end without an API key."""
    from claimcheck.match import Matcher
    from claimcheck.pipeline import run_pipeline
    from scripts.generate_bills import write_pdf
    from tests.test_weekend2 import FakeLLM, truth_json

    nonpay = load_non_payable(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")
    Faker.seed(4)
    bill = make_bill(1, random.Random(4), Faker("en_IN"), nonpay)
    pdf = tmp_path / "bill.pdf"
    write_pdf(bill, pdf)
    matcher = Matcher(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")
    result = run_pipeline(pdf, FakeLLM([truth_json(bill)]), matcher, sum_insured=300000)
    assert result.payout is not None
    assert result.payout.estimated_payout + sum(result.payout.deductions_by_reason.values()) \
        == result.payout.net_billed
    assert run_pipeline(pdf, FakeLLM([truth_json(bill)]), matcher).payout is None  # no SI -> no payout


def test_caveats_come_with_every_estimate():
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 2000)]), 300000)
    assert r.caveats == load_policy()["report_caveats"]
    text = " ".join(r.caveats)
    assert "not a claim decision" in text and "differential billing" in text


def test_policy_file_matches_2024_25_wording():
    """Guard the numbers re-checked against New India UIN NIAHLIP25044V022425 on 2026-11-28."""
    p = load_policy()
    assert (p["room_rent"]["pct_of_sum_insured"], p["room_rent"]["max_per_day"]) == (2, 5000)
    assert (p["icu"]["pct_of_sum_insured"], p["icu"]["max_per_day"]) == (5, 10000)
    assert p["co_payment_pct"] == 5
    assert p["proportionate_deduction"]["exempt_categories"] == ["pharmacy"]  # "cost of medicines"
    assert p["sub_limits"]["cataract"]["max_per_eye_per_policy_year"] == 40000
    assert p["ambulance"]["max_per_hospitalisation"] == 2000 and p["ambulance"]["clause"] == "4.1.1 e"
    assert any("NIAHLIP25044V022425" in s["name"] for s in p["sources"])



def ambulance(desc, amount):
    return line(desc, C.MISC, 1, amount, S.SUBJECT_TO_LIMIT, "ambulance")


def test_ambulance_under_cap_is_paid_in_full():
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 2000), ambulance("Ambulance Charges", 1500)]), 300000)
    assert r.items[1].admissible == D("1500.00") and r.items[1].reason == ""


def test_ambulance_over_cap_is_paid_up_to_2000():
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 2000), ambulance("Ambulance Charges", 3000)]), 300000)
    assert r.items[1].admissible == D("2000.00")
    assert r.deductions_by_reason["Ambulance above limit"] == D("1000.00")


def test_several_ambulance_lines_share_one_cap():
    # 1,500 + 1,500 = 3,000 -> capped at 2,000 for the whole hospitalisation, split 1,000 / 1,000
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 2000), ambulance("Ambulance - pickup", 1500),
                             ambulance("Ambulance - drop", 1500)]), 300000)
    assert [i.admissible for i in r.items[1:]] == [D("1000.00"), D("1000.00")]


def test_ambulance_gets_no_proportionate_ratio_and_is_not_room_rent():
    # SI 50,000: room limit 1,000/day; room 2,000 -> ratio 0.5. Ambulance 1,800 is NOT halved,
    # and is NOT capped at the room limit even though its status is subject_to_limit.
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 2000), ambulance("Ambulance Charges", 1800)]), 50000)
    assert r.proportion_ratio == D("0.5")
    assert r.items[1].admissible == D("1800.00")


def test_ambulance_cap_comes_from_the_policy_file():
    policy = copy.deepcopy(load_policy())
    policy["ambulance"]["max_per_hospitalisation"] = 500
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 2000), ambulance("Ambulance Charges", 1500)]),
                       300000, policy)
    assert r.items[1].admissible == D("500.00")


def test_icu_category_uses_icu_limit_without_icu_in_the_name():
    # The category decides, not the words: "Critical Care Bed" has no 'ICU' in it
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 2000),
                             line("Critical Care Bed", C.ICU, 2, 12000, S.SUBJECT_TO_LIMIT)], days=3), 300000)
    assert r.eligible_icu_per_day == D("10000.00")            # min(5% of 3L = 15,000, 10,000)
    assert r.items[1].admissible == D("20000.00") and r.items[1].group == "ICU above limit"
    assert r.proportion_ratio == 1                             # ICU never sets the ratio


def test_icu_words_still_work_as_fallback_for_room_category():
    r = compute_payout(make([line("ICCU Charges", C.ROOM, 1, 12000), line("Doctor", C.DOCTOR, 1, 1000)]), 300000)
    assert r.items[0].admissible == D("10000.00") and r.proportion_ratio == 1
