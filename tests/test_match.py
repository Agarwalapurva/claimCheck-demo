"""Matcher tests. No embedding model needed: BM25-only, plus a fake embedder
to check that the fusion code path works."""
import pytest

from claimcheck.match import Matcher, lexical_similarity, skeleton
from claimcheck.schemas import PayableStatus
from tests.test_generator import ROOT

REF = ROOT / "data" / "reference" / "irdai_non_payable_items.csv"


@pytest.fixture(scope="module")
def matcher():
    return Matcher(REF, embedder=None)


@pytest.mark.parametrize("desc, expected", [
    ("Surgical Gloves", "gloves"),               # alias
    ("STERILE GLOVES x 10", "gloves"),           # caps + packaging noise
    ("Adult Diaper", "diaper of any type"),
    ("LS BELT", "lumbo sacral belt"),
    ("Admission Kit", "admission kit"),          # List II
    ("Cotton Roll", "cotton"),                   # List III
    ("Ambulance Collar", "ambulance collar"),    # a different List I item: still not covered
])
def test_non_payable_items_are_found(matcher, desc, expected):
    m = matcher.match(desc, "consumable")
    assert m.status == PayableStatus.NON_PAYABLE
    assert m.reference_item == expected


@pytest.mark.parametrize("desc, category", [
    ("Nursing Charges", "nursing"),              # vs 'special nursing charges'
    ("Infusion Set", "consumable"),              # vs 'infusion pump - cost'
    ("Oxygen Therapy Charges", "procedure"),     # vs 'oxygen mask'
    ("ECG", "investigation"),                    # vs 'ecg electrodes'
    ("Inj. Ceftriaxone 1g", "pharmacy"),
])
def test_lookalike_payable_items_are_not_flagged(matcher, desc, category):
    assert matcher.match(desc, category).status == PayableStatus.PAYABLE


def test_room_rent_is_subject_to_limit(matcher):
    assert matcher.match("Room Rent - Deluxe", "room").status == PayableStatus.SUBJECT_TO_LIMIT


def test_skeleton_and_two_way_similarity():
    assert skeleton("surcharges") == "srchrgs"
    assert lexical_similarity("Nursing Charges", "special nursing charges") < 0.7
    assert lexical_similarity("Lozneges", "lozenges") >= 0.7  # typo caught via skeleton


class FakeEmbedder:
    """Vectors from letter counts: enough to exercise the hybrid code path."""
    def embed(self, texts):
        return [[t.lower().count(c) for c in "abcdefghijklmnopqrstuvwxyz"] for t in texts]


def test_hybrid_path_runs_with_an_embedder():
    m = Matcher(REF, embedder=FakeEmbedder()).match("Surgical Gloves", "consumable")
    assert m.status == PayableStatus.NON_PAYABLE and m.reference_item == "gloves"
    assert 0 < m.semantic <= 1


@pytest.mark.parametrize("desc", ["Ambulance Chrgs", "AMBULANCE CHARGES", "Road Ambulance"])
def test_road_ambulance_is_covered_with_limit_not_rejected(matcher, desc):
    """List I names 'ambulance', but policy cl. 4.1.1(e) covers road ambulance up to a cap:
    the specific clause wins, so the line is subject to limit."""
    m = matcher.match(desc, "misc")
    assert m.status == PayableStatus.SUBJECT_TO_LIMIT
    assert m.reference_item == "ambulance" and "4.1.1 e" in m.reason


def test_icu_category_is_subject_to_limit(matcher):
    assert matcher.match("ICU Bed Charges", "icu").status == PayableStatus.SUBJECT_TO_LIMIT
