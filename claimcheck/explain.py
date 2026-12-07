"""Step 6: explain every deduction with a genuine quote from the policy wording (RAG).

  1. Code turns each deduction into a search question (no LLM): a non-payable item is
     searched by its own name; a rule (room cap, co-pay, ...) by a fixed description.
  2. The clause search (hybrid + reranker) offers the top clauses for each deduction.
  3. ONE LLM call per bill writes all explanations. It sees only the deduction facts (numbers
     come from the payout engine) and the offered clauses, and must return a clause ID, an
     exact quote and one or two plain sentences.
  4. Nothing the LLM says is trusted:
       * the quote must appear in that clause (claimcheck/citations.py), and the clause must
         be one of those offered for that deduction;
       * the explanation may not contain any number that is not in the facts or the quote;
       * for a rule deduction the quote must STATE that rule: its numbers from the policy YAML
         (room cap: 2% and 5000) or key word ("proportion"). A real quote from a nearby clause
         that does not state the rule (e.g. 4.1 Note for the room cap) is rejected.
     Failures get one retry with feedback; then a plain template sentence and
     "Not found in policy wording" are shown instead.
  5. No LLM (or no quota)? Template sentences for everything, still correct, just plainer.
"""
import json
import re
from dataclasses import dataclass, field
from decimal import Decimal

from claimcheck.citations import NOT_FOUND, CitationCheck, check_citation
from claimcheck.clauses import Clause
from claimcheck.llm import LLMClient, LLMResponse, LLMUnavailableError
from claimcheck.payout import PayoutResult, load_policy
from claimcheck.policy_search import ClauseSearcher
from claimcheck.schemas import Bill

OFFERED = 3            # clauses offered to the LLM per deduction
CLAUSE_CHARS = 900     # long clauses are trimmed to keep the prompt small

# Rule deductions -> search question, written once by hand (no LLM involved)
RULE_QUERIES = {
    "Room rent above limit": "room rent boarding nursing expenses limit per day percent of sum insured",
    "ICU above limit": "intensive care unit ICU ICCU expenses limit per day",
    "Proportionate deduction": "room rent exceeds limit other expenses paid in same proportion except medicines",
    "Ambulance above limit": "road ambulance expenses maximum per hospitalisation",
    "Co-payment": "co-payment applicable to each and every claim",
    "Above sum insured": "indemnify hospitalisation medical expenses up to the sum insured",
}

SYSTEM_PROMPT = """You explain deductions on an Indian health-insurance claim estimate to a patient.
Use ONLY the policy clauses given with each deduction. Return ONLY JSON:
{"explanations": [{"id": <deduction id>, "clause_id": "<one of the offered clause ids>",
  "quote": "<3 to 25 consecutive words copied EXACTLY from that clause>",
  "explanation": "<one or two short plain-English sentences>"}]}
Rules:
- One entry per deduction id. Pick the clause that actually states the rule or lists the item.
- If a deduction has "quote_must_contain", your quote must include those numbers or words.
- The quote must be copied word for word from the chosen clause, not paraphrased.
- In the explanation use only numbers that appear in that deduction's facts or in your quote.
- Do not give advice, guess, or mention anything the clauses do not say."""


@dataclass
class Deduction:
    id: int
    kind: str                 # payout group, e.g. "Non-payable items", "Co-payment"
    item: str                 # bill line (non-payable) or the rule name
    amount: Decimal           # rupees not paid because of this
    facts: dict               # numbers/words from the payout engine the LLM may use
    query: str                # search question built by code
    reference_item: str | None = None
    must_quote: list[str] = field(default_factory=list)   # numbers/words the quote must contain


@dataclass
class Explanation:
    deduction: Deduction
    text: str
    citation: CitationCheck | None      # None = template, nothing quoted
    source: str                         # "llm" or "template"
    offered: list[str] = field(default_factory=list)   # clause ids offered (for evaluation)
    first_try_issues: list[str] = field(default_factory=list)
    last_issues: list[str] = field(default_factory=list)   # why it ended as a template (if it did)

    @property
    def cited(self) -> str:
        return self.citation.display if self.citation and self.citation.ok else NOT_FOUND


def rupees(x: Decimal) -> str:
    return f"Rs {x:,.2f}"


def must_quote(kind: str, policy: dict) -> list[str]:
    """What a quote must contain to actually state the rule behind this deduction.
    Numbers come from the policy YAML, never from code."""
    room, icu = policy["room_rent"], policy["icu"]
    return {
        "Room rent above limit": [f"{room['pct_of_sum_insured']}%", str(room["max_per_day"])],
        "ICU above limit": [f"{icu['pct_of_sum_insured']}%", str(icu["max_per_day"])],
        "Co-payment": [f"{policy['co_payment_pct']}%"],
        "Ambulance above limit": [str(policy["ambulance"]["max_per_hospitalisation"])],
        "Proportionate deduction": ["proportion"],
        "Above sum insured": ["sum insured"],
    }.get(kind, [])


def missing_support(quote: str, required: list[str]) -> list[str]:
    """Required terms absent from the quote. Numbers compare by value ('Rs.5000/-' has 5000,
    '10,000' has 10000); words compare case-insensitively."""
    have_numbers, low = _numbers(quote), quote.lower()
    missing = []
    for term in required:
        nums = _numbers(term)
        ok = nums <= have_numbers if nums else term.lower() in low
        if not ok:
            missing.append(term)
    return missing


def collect_deductions(bill: Bill, payout: PayoutResult, policy: dict | None = None) -> list[Deduction]:
    """One deduction per non-payable line, one per rule group (room cap, co-pay, ...)."""
    policy = policy or load_policy()
    out: list[Deduction] = []
    groups: dict[str, Decimal] = {}
    for li, it in zip(bill.line_items, payout.items):
        if it.deduction <= 0:
            continue
        if it.group == "Non-payable items":
            name = li.reference_item or li.description
            out.append(Deduction(len(out) + 1, it.group, li.description, it.deduction,
                                 {"item": li.description, "amount_not_paid": rupees(it.deduction)},
                                 name, li.reference_item))
        else:
            groups[it.group] = groups.get(it.group, Decimal(0)) + it.deduction
    for g in ("Co-payment", "Above sum insured"):
        if payout.deductions_by_reason.get(g):
            groups[g] = payout.deductions_by_reason[g]
    for g, amount in groups.items():
        facts = {"amount_not_paid": rupees(amount)}
        if g == "Room rent above limit":
            facts["eligible_room_per_day"] = rupees(payout.eligible_room_per_day)
        elif g == "ICU above limit":
            facts["eligible_icu_per_day"] = rupees(payout.eligible_icu_per_day)
        elif g == "Proportionate deduction":
            facts["share_paid"] = f"{payout.proportion_ratio:.2%}"
        elif g == "Above sum insured":
            facts["sum_insured"] = rupees(payout.sum_insured)
        out.append(Deduction(len(out) + 1, g, g, amount, facts, RULE_QUERIES.get(g, g),
                             must_quote=must_quote(g, policy)))
    return out


def template(d: Deduction) -> str:
    """Plain sentence built only from payout facts: used when the LLM is off or fails."""
    if d.kind == "Non-payable items":
        return f"{d.item} is not paid ({d.facts['amount_not_paid']}): it is on the IRDAI list of non-payable items."
    return {
        "Room rent above limit": f"Room, boarding and nursing are paid up to {d.facts.get('eligible_room_per_day')} "
                                 f"per day; {d.facts['amount_not_paid']} above that is not paid.",
        "ICU above limit": f"ICU charges are paid up to {d.facts.get('eligible_icu_per_day')} per day; "
                           f"{d.facts['amount_not_paid']} above that is not paid.",
        "Proportionate deduction": f"Because the room cost more than the limit, other room-linked charges are paid "
                                   f"at {d.facts.get('share_paid')}; medicines are not cut. Not paid: {d.facts['amount_not_paid']}.",
        "Ambulance above limit": f"Road ambulance is paid up to the policy's per-hospitalisation limit; "
                                 f"{d.facts['amount_not_paid']} above it is not paid.",
        "Co-payment": f"You pay a share of every claim yourself (co-payment): {d.facts['amount_not_paid']}.",
        "Above sum insured": f"The claim is paid only up to the sum insured of {d.facts.get('sum_insured')}; "
                             f"{d.facts['amount_not_paid']} above it is not paid.",
    }.get(d.kind, f"Not paid: {d.facts['amount_not_paid']}.")


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[Decimal]:
    return {Decimal(n.replace(",", "")).normalize() for n in _NUM.findall(text)}


def invented_numbers(explanation: str, d: Deduction, quote: str, clause_id: str = "") -> set[Decimal]:
    """Numbers in the explanation that are in neither the facts, the quote, nor the clause ID."""
    allowed = _numbers(" ".join(str(v) for v in d.facts.values()) + f" {quote} {clause_id}")
    return _numbers(explanation) - allowed


class Explainer:
    def __init__(self, clauses: list[Clause], searcher: ClauseSearcher, llm: LLMClient | None = None,
                 policy: dict | None = None):
        self.by_id = {c.id: c for c in clauses}
        self.policy = policy or load_policy()
        self.searcher, self.llm = searcher, llm
        self.calls: list[LLMResponse] = []

    def offer(self, d: Deduction) -> list[Clause]:
        return [h.clause for h in self.searcher.search(d.query, k=OFFERED)]

    def explain(self, bill: Bill, payout: PayoutResult) -> list[Explanation]:
        deductions = collect_deductions(bill, payout, self.policy)
        offered = {d.id: self.offer(d) for d in deductions}
        results = {d.id: Explanation(d, template(d), None, "template", [c.id for c in offered[d.id]])
                   for d in deductions}
        if not self.llm or not deductions:
            return list(results.values())

        todo, feedback = list(deductions), {}
        for attempt in (1, 2):                      # first try + one retry for the failures
            try:
                replies = self._ask(todo, offered, feedback)
            except LLMUnavailableError:
                raise                               # infrastructure: let the caller decide
            except Exception:                       # unusable reply: keep templates
                break
            failed = []
            for d in todo:
                problems, citation, text = self._check(d, replies.get(d.id), offered[d.id])
                if attempt == 1:
                    results[d.id].first_try_issues = problems
                results[d.id].last_issues = problems
                if problems:
                    failed.append(d)
                    feedback[d.id] = "; ".join(problems)
                else:
                    results[d.id] = Explanation(d, text, citation, "llm", [c.id for c in offered[d.id]],
                                                results[d.id].first_try_issues)
            todo = failed
            if not todo:
                break
        return list(results.values())

    def _ask(self, todo: list[Deduction], offered: dict, feedback: dict) -> dict[int, dict]:
        payload = [{"id": d.id, "deduction": d.kind, "item": d.item, "facts": d.facts,
                    **({"quote_must_contain": d.must_quote} if d.must_quote else {}),
                    **({"previous_answer_problem": feedback[d.id]} if d.id in feedback else {}),
                    "clauses": [{"clause_id": c.id, "title": c.title, "text": c.text[:CLAUSE_CHARS]}
                                for c in offered[d.id]]} for d in todo]
        resp = self.llm.complete_json(SYSTEM_PROMPT, json.dumps({"deductions": payload}, ensure_ascii=False))
        self.calls.append(resp)
        data = json.loads(resp.text)
        return {int(e["id"]): e for e in data.get("explanations", []) if "id" in e}

    def _check(self, d: Deduction, reply: dict | None, offered: list[Clause]):
        if not reply:
            return ["no explanation returned"], None, ""
        cid, quote, text = str(reply.get("clause_id", "")), str(reply.get("quote", "")), str(reply.get("explanation", ""))
        problems = []
        if cid not in {c.id for c in offered}:
            problems.append(f"clause {cid!r} was not one of the offered clauses")
        citation = check_citation(self.by_id, cid, quote)
        if not citation.ok:
            problems.append(f"{citation.reason}: {quote[:160]!r}")   # keep the rejected quote
        lacking = missing_support(quote, d.must_quote)
        if lacking:
            problems.append(f"quote does not state the rule; it must contain {lacking}")
        extra = invented_numbers(text, d, quote, cid)
        if extra:
            problems.append(f"numbers not in the facts or quote: {sorted(str(x) for x in extra)}")
        if not text.strip():
            problems.append("empty explanation")
        return problems, citation, text.strip()
