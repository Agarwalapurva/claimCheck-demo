import random
from pathlib import Path

import pytest
from faker import Faker

from claimcheck.doc_types import get_doc_type, load_doc_types
from claimcheck.schemas import Bill, PayableStatus
from scripts.generate_bills import load_non_payable, make_bill, write_pdf

ROOT = Path(__file__).resolve().parent.parent
NON_PAYABLE = load_non_payable(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")


@pytest.fixture
def bills():
    rng, fake = random.Random(1), Faker("en_IN")
    Faker.seed(1)
    return [make_bill(i, rng, fake, NON_PAYABLE) for i in range(1, 21)]


def test_bills_validate_and_totals_add_up(bills):
    for b in bills:
        Bill.model_validate(b.model_dump())  # re-validate round trip
        assert abs(sum(i.amount for i in b.line_items) - b.gross_total) < 1


def test_every_bill_has_room_rent_and_non_payable_items(bills):
    for b in bills:
        statuses = [i.payable_status for i in b.line_items]
        assert PayableStatus.SUBJECT_TO_LIMIT in statuses
        assert statuses.count(PayableStatus.NON_PAYABLE) >= 2


def test_non_payable_items_use_aliases_not_only_canonical_names(bills):
    descs = [i.description for b in bills for i in b.line_items
             if i.payable_status == PayableStatus.NON_PAYABLE]
    canon = {r["canonical"] for r in NON_PAYABLE}
    assert any(d not in canon for d in descs)


def test_same_seed_gives_same_bills():
    a = make_bill(1, random.Random(5), (Faker.seed(5), Faker("en_IN"))[1], NON_PAYABLE)
    b = make_bill(1, random.Random(5), (Faker.seed(5), Faker("en_IN"))[1], NON_PAYABLE)
    assert a.model_dump() == b.model_dump()


def test_pdf_is_written(bills, tmp_path):
    out = tmp_path / "bill.pdf"
    write_pdf(bills[0], out)
    assert out.stat().st_size > 1000


def test_doc_types_registry():
    types = load_doc_types()
    assert get_doc_type("health_bill").status == "active"
    assert "offer_letter" in types


def test_some_bills_have_icu_days_with_ward_nursing_only():
    import random as _r
    from faker import Faker as _F
    from scripts.generate_bills import load_non_payable, make_bill
    nonpay = load_non_payable(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")
    _F.seed(9)
    fake, rng = _F("en_IN"), _r.Random(9)
    bills = [make_bill(i, rng, fake, nonpay) for i in range(60)]
    with_icu = [b for b in bills if any(li.category.value == "icu" for li in b.line_items)]
    assert 5 <= len(with_icu) <= 30                     # roughly a quarter of multi-day stays
    for b in with_icu:
        cat = {li.category.value: li for li in b.line_items}
        assert cat["room"].quantity + cat["icu"].quantity == b.length_of_stay
        assert cat["nursing"].quantity == cat["room"].quantity  # ICU includes critical care nursing
        assert cat["icu"].payable_status.value == "subject_to_limit"
