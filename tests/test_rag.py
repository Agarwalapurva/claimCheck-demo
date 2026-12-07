"""Clause splitting, clause search and citation checks on a small MADE-UP policy text
(the real wording stays in data/private/ and is never committed)."""
import pytest

from claimcheck.clauses import Clause
from claimcheck.citations import NOT_FOUND, check_citation
from claimcheck.clauses import split_clauses
from claimcheck.policy_search import ClauseSearcher

FAKE_WORDING = """
Page 1 of 3
UIN: TEST123
AROGYA SANJEEVANI POLICY, TEST INSURER
1. PREAMBLE
This policy is a contract.
3. DEFINITIONS
2. OPERATIVE CLAUSE
The company will pay hospital expenses.
3. DEFINITIONS
3.1. Room Rent means the amount charged for room and boarding.
4. COVERAGE
4.1. Hospitalization
a. Room Rent, Boarding, Nursing Expenses up to 2% of the sum insured per day.
4.1.1. Other expenses
e. Road ambulance up to Rs.2000/- per hospitalisation.
Note:
b. All other expenses are paid in the same proportion, with the exception of cost of medicines.
Interest is 4.12%. of the amount
5. Waiting Period
5.1 Specific Waiting Period
1. Cataract
2. Hernia of all types
3. Hydrocele
4. Gout
5. Fistula
6. Piles
5.2 First thirty days
9.5
Co-payment
Each and every claim is subject to a Co-Payment of 5%.
Annexure-A
List I – Items for which coverage is not available in the policy
S
No
Item
1
BABY FOOD
2
GLOVES
List II – Items that are to be subsumed into Room Charges
1
ADMISSION KIT
Annexure-B
Ombudsman addresses that must not be parsed
"""


def clauses():
    return split_clauses(FAKE_WORDING)


def by_id():
    return {c.id: c for c in clauses()}


def test_sections_must_come_in_order_and_list_items_are_not_sections():
    ids = [c.id for c in clauses()]
    assert ids.count("3") == 1          # the stray out-of-order "3. DEFINITIONS" line is not a 2nd section
    assert "6" not in ids               # "6. Piles" continues the 5.1 list (after item 5), not a section
    assert {"1", "2", "3", "4", "5"} <= set(ids)


def test_clause_ids_notes_and_bare_numbers():
    c = by_id()
    assert "4.1" in c and "4.1.1" in c and "5.1" in c and "5.2" in c
    assert "proportion" in c["4.1 Note"].text            # Note belongs to 4.1, not 4.1.1
    assert "4.12" not in c                               # a percentage in a sentence is not a clause
    assert "9.5" not in c                                # 9.5 is not in section 5 -> not a clause here


def test_annexure_items_become_clauses_and_parsing_stops_at_annexure_b():
    c = by_id()
    assert c["Annexure A List I #2"].title == "GLOVES"
    assert c["Annexure A List II #1"].title == "ADMISSION KIT"
    assert not any("Ombudsman" in x.text for x in clauses())
    assert not any("Page 1 of 3" in x.text or "UIN:" in x.text for x in clauses())   # noise dropped


def test_search_finds_the_right_clause():
    s = ClauseSearcher(clauses())
    assert s.search("surgical gloves on my bill", k=1)[0].clause.id == "Annexure A List I #2"
    assert s.search("other expenses paid in proportion, medicines excepted", k=1)[0].clause.id == "4.1 Note"


def test_citation_passes_only_for_text_really_in_that_clause():
    c = by_id()
    ok = check_citation(c, "4.1 Note", "with the exception of  COST of medicines")  # case/space forgiven
    assert ok.ok and ok.display.startswith("cl. 4.1 Note")
    wrong_clause = check_citation(c, "4.1", "with the exception of cost of medicines")
    invented = check_citation(c, "4.1 Note", "with the exception of ICU charges")
    missing = check_citation(c, "4.9", "anything at all here")
    too_short = check_citation(c, "4.1 Note", "medicines")
    for bad in (wrong_clause, invented, missing, too_short):
        assert not bad.ok and bad.display == NOT_FOUND


class FakeReranker:
    """Scores a clause by how many query words it contains, plus a bonus for '%' (a limit)."""
    def score(self, query, docs):
        q = set(query.lower().split())
        return [len(q & set(d.lower().split())) + (5 if "%" in d else 0) for d in docs]


def test_reranker_reorders_the_top_candidates():
    plain = ClauseSearcher(clauses())
    reranked = ClauseSearcher(clauses(), reranker=FakeReranker())
    query = "room rent limit"
    assert plain.search(query, k=1)[0].clause.id == "3.1"                 # the definition wins on words
    assert reranked.search(query, k=1)[0].clause.id == "4.1"              # the reranker prefers the limit
    assert {h.clause.id for h in reranked.search(query, k=3)} <= {c.id for c in clauses()}


ROOM_CLAUSE = {"4.1": Clause("4.1", "Hospitalization", "a. Room Rent, Boarding, Nursing Expenses up to 2% of the "
                                                       "sum insured subject to maximum of Rs.5000/-, per day. "
                                                       "b. ICU up to 5% subject to maximum of Rs.10,000/- per day")}


@pytest.mark.parametrize("quote", [
    "subject to maximum of Rs.5000/- per day.",          # the real dev failure: comma dropped, full stop added
    "maximum of Rs. 5000 /-, per day",                    # spacing
    "Nursing\u2011Expenses up to 2%",                     # non-breaking hyphen instead of comma/space
    "maximum of Rs.10000/- per day",                      # 10,000 written without the comma
])
def test_punctuation_and_hyphen_style_are_forgiven(quote):
    assert check_citation(ROOM_CLAUSE, "4.1", quote).ok


@pytest.mark.parametrize("quote", [
    "subject to maximum of Rs.6000/-, per day",           # digit changed
    "up to 3% of the sum insured",                         # number changed
    "subject to minimum of Rs.5000/-, per day",           # word changed
    "of the insured sum up to 2%",                         # words reordered
    "maximum of Rs.500/-, per day",                        # 500 is not 5000 (word boundary)
    "subject to maximum of Rs.5000/-, per day for all",   # words added
])
def test_changed_words_or_numbers_still_fail(quote):
    assert not check_citation(ROOM_CLAUSE, "4.1", quote).ok
