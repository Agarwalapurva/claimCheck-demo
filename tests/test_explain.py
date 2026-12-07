"""Deduction explanations with citations, on MADE-UP clauses and a fake LLM (no tokens)."""
import json
from decimal import Decimal as D

import pytest

from claimcheck.citations import NOT_FOUND
from claimcheck.clauses import Clause
from claimcheck.explain import Explainer, collect_deductions, invented_numbers
from claimcheck.payout import compute_payout
from claimcheck.policy_search import ClauseSearcher
from claimcheck.schemas import ItemCategory as C, PayableStatus as S
from tests.test_payout import line, make
from tests.test_weekend2 import FakeLLM

CLAUSES = [
    Clause("3.51", "Room Rent means", "Room Rent means the amount charged by a hospital towards Room and Boarding"),
    Clause("4.1", "Hospitalization", "Room Rent, Boarding, Nursing Expenses as provided by the Hospital up to 2% of the "
                                     "sum insured subject to maximum of Rs.5000/-, per day."),
    Clause("4.1 Note", "Note", "In case of admission to a room at rates exceeding the aforesaid limits, the "
                               "reimbursement of all other expenses, with the exception of cost of medicines, shall be "
                               "effected in the same proportion as the admissible rate per day bears to the actual rate"),
    Clause("9.5", "Co-payment", "Each and every claim under the Policy shall be subject to a Co-Payment of 5% "
                                "applicable to claim amount admissible and payable"),
    Clause("Annexure A List I #56", "GLOVES", "GLOVES"),
    Clause("Annexure A List I #1", "BABY FOOD", "BABY FOOD"),
]


@pytest.fixture
def case():
    # SI 50,000: room limit 1,000/day; room 2,000 -> ratio 0.5. Gloves non-payable.
    bill = make([line("Room Rent", C.ROOM, 1, 2000), line("Doctor", C.DOCTOR, 1, 1000),
                 line("Surgical Gloves", C.CONSUMABLE, 1, 300, S.NON_PAYABLE, "gloves")])
    return bill, compute_payout(bill, 50000)


def explainer(llm=None):
    return Explainer(CLAUSES, ClauseSearcher(CLAUSES), llm)


GOOD = {"explanations": [
    {"id": 1, "clause_id": "Annexure A List I #56", "quote": "GLOVES",
     "explanation": "Gloves are on the list of items this policy does not pay for."},
    {"id": 2, "clause_id": "4.1", "quote": "up to 2% of the sum insured subject to maximum of Rs.5000/-, per day",
     "explanation": "Room, boarding and nursing are paid up to Rs 1,000.00 per day for your sum insured."},
    {"id": 3, "clause_id": "4.1 Note", "quote": "shall be effected in the same proportion as the admissible rate per day",
     "explanation": "Your room cost more than allowed, so other charges are paid in the same proportion."},
    {"id": 4, "clause_id": "9.5", "quote": "subject to a Co-Payment of 5%",
     "explanation": "You pay 5% of every claim yourself."}]}


def test_deductions_are_collected_from_the_payout(case):
    bill, payout = case
    ds = collect_deductions(bill, payout)
    assert [d.kind for d in ds] == ["Non-payable items", "Room rent above limit", "Proportionate deduction",
                                    "Co-payment"]
    assert ds[0].query == "gloves" and ds[0].amount == D("300.00")
    assert sum(d.amount for d in ds) == payout.patient_pays          # every rupee is explained


def test_without_llm_every_deduction_gets_a_template_and_no_quote(case):
    out = explainer().explain(*case)
    assert all(e.source == "template" and e.cited == NOT_FOUND for e in out)
    assert "Rs 1,000.00 per day" in out[1].text                     # numbers come from the payout engine


def test_good_llm_answers_pass_all_checks(case):
    out = explainer(FakeLLM([json.dumps(GOOD)])).explain(*case)
    assert [e.source for e in out] == ["llm"] * 4
    assert out[0].cited == 'cl. Annexure A List I #56: "GLOVES"'   # one-word quote OK: it is the whole clause
    assert all(e.first_try_issues == [] for e in out)


def test_invented_quote_gets_one_retry_then_is_accepted(case):
    bad = json.loads(json.dumps(GOOD))
    bad["explanations"][3]["quote"] = "co-payment is waived for senior citizens"   # not in the clause
    llm = FakeLLM([json.dumps(bad), json.dumps({"explanations": [GOOD["explanations"][3]]})])
    out = explainer(llm).explain(*case)
    assert out[3].source == "llm" and out[3].first_try_issues      # fixed on retry, problem recorded
    assert "previous_answer_problem" in llm.prompts[1]
    assert '"id": 1' not in llm.prompts[1]                           # only the failed one is re-asked


def test_invented_number_falls_back_to_template_after_retry(case):
    bad = json.loads(json.dumps(GOOD))
    bad["explanations"][1]["explanation"] = "Rooms are paid up to Rs 7,000 per day."   # 7000: not in facts/quote
    retry = {"explanations": [bad["explanations"][1]]}
    out = explainer(FakeLLM([json.dumps(bad), json.dumps(retry)])).explain(*case)
    assert out[1].source == "template" and out[1].cited == NOT_FOUND
    assert any("numbers not in the facts" in p for p in out[1].first_try_issues)


def test_clause_that_was_not_offered_is_rejected(case):
    bad = json.loads(json.dumps(GOOD))
    bad["explanations"][0].update(clause_id="Annexure A List I #1", quote="BABY FOOD")  # real clause, wrong item
    out = explainer(FakeLLM([json.dumps(bad), json.dumps(bad)])).explain(*case)
    assert out[0].source == "template"


def test_number_check_allows_facts_quote_and_clause_id(case):
    d = collect_deductions(*case)[3]                                  # co-payment
    assert invented_numbers("Under clause 9.5 you pay 5%, which is Rs 75.00 here.", d,
                            "subject to a Co-Payment of 5%", "9.5") == set()
    assert invented_numbers("You pay 10%.", d, "subject to a Co-Payment of 5%", "9.5") == {D("10")}


def test_real_quote_that_does_not_state_the_rule_is_rejected(case):
    """The dev failure: room cap cited to 4.1 Note. The quote is genuine but has no 2% / 5000."""
    bad = json.loads(json.dumps(GOOD))
    bad["explanations"][1].update(clause_id="4.1 Note",
                                  quote="In case of admission to a room at rates exceeding the aforesaid limits")
    llm = FakeLLM([json.dumps(bad), json.dumps({"explanations": [GOOD["explanations"][1]]})])
    out = explainer(llm).explain(*case)
    assert any("does not state the rule" in p for p in out[1].first_try_issues)
    assert out[1].source == "llm" and out[1].citation.clause_id == "4.1"     # fixed on the retry
    assert '"quote_must_contain": ["2%", "5000"]' in llm.prompts[0]          # requirement given up front


def test_required_terms_come_from_the_policy_file(case):
    import copy
    from claimcheck.explain import missing_support, must_quote
    from claimcheck.payout import load_policy
    policy = copy.deepcopy(load_policy())
    assert must_quote("Room rent above limit", policy) == ["2%", "5000"]
    policy["room_rent"]["max_per_day"] = 6000
    assert must_quote("Room rent above limit", policy) == ["2%", "6000"]
    assert missing_support("up to 2% ... maximum of Rs.5000/-, per day", ["2%", "5000"]) == []
    assert missing_support("ICU up to 5% subject to maximum of Rs.10,000/-", ["5%", "10000"]) == []
    assert missing_support("exceeding the aforesaid limits", ["2%", "5000"]) == ["2%", "5000"]


def test_template_fallback_records_why(case):
    bad = json.loads(json.dumps(GOOD))
    bad["explanations"][1]["explanation"] = "Rooms are paid up to Rs 7,000 per day."
    out = explainer(FakeLLM([json.dumps(bad), json.dumps({"explanations": [bad["explanations"][1]]})])).explain(*case)
    assert out[1].source == "template" and any("numbers not in the facts" in i for i in out[1].last_issues)
    assert out[0].last_issues == []
