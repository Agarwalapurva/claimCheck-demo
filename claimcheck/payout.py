"""Step 5: the payout engine. Bill with payable statuses -> estimated insurer payout.

Plain, tested Python. No LLM here: the LLM only reads the bill; the matcher says what is
payable; this module does the money. Every limit comes from the policy YAML.

Arogya Sanjeevani rules applied, in order:
  1. Bill discount is shared pro-rata across all items (the insurer pays on what the
     patient actually owes, not on the pre-discount price).
  2. Non-payable items (IRDAI Annexure A) are removed.
  3. Room rent, boarding and nursing are capped TOGETHER per day ("all inclusive", NIA cl. 4.1 a):
     (room + nursing) <= min(2% of sum insured, Rs 5,000) x ward days. The capped amount is
     shared between the room and nursing lines pro-rata. ICU lines: min(5%, Rs 10,000) per day.
  4. Proportionate deduction (New India UIN NIAHLIP25044V022425 cl. 4.1 Note b; ICICI cl. 4.1
     Note 2): if the room's daily rent is above the eligible limit, other admissible items are
     paid in the ratio eligible / actual, "with the exception of cost of medicines"
     (exempt_categories in the YAML = pharmacy).
  5. Co-payment (NIA cl. 9.5 / ICICI cl. 9.3): 5% of the admissible amount.
  6. The result cannot exceed the sum insured.

Interpretation choices (documented because the wording leaves room):
  * Exemptions follow the policy wording (medicines only). Some sources say IRDAI also bars
    the ratio on ICU, diagnostics, implants and devices; that is unverified in primary text,
    so it is a report caveat (report_caveats in the YAML), not a rule.
  * Hospitals without differential billing (same price whatever the room) should get no
    proportionate deduction. A bill cannot show this, so it is a caveat, not a rule.
  * The ratio is limit / actual daily (room + nursing) charge: the same quantity that is capped.
    Nursing is inside the cap, so it never gets the ratio too (no double deduction).
  * The cap is compared with what was actually charged after the bill discount.
  * The proportionate ratio comes from the normal room. ICU lines are capped at the ICU limit
    but do not set the ratio.
  * ICU lines are recognised by the icu category; the words "ICU/ICCU/intensive care" are only
    a fallback for lines the LLM labelled as room.
  * Road ambulance (cl. 4.1.1 e) is covered up to its per-hospitalisation cap even though
    List I also names "ambulance": the specific benefit clause wins (owner's decision). The
    matcher labels it subject_to_limit; all ambulance lines share the cap; no ratio applied.
  * Not handled in v1: sub-limits (cataract, modern treatments), cumulative bonus on top of
    the sum insured, pre/post-hospitalisation.

Money is Decimal, rounded to paise, so totals add up exactly (floats would drift).
"""
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import yaml

from claimcheck.schemas import Bill, ItemCategory, LineItem, PayableStatus

ROOT = Path(__file__).resolve().parents[1]
POLICY_YAML = ROOT / "data" / "reference" / "arogya_sanjeevani_limits.yaml"
ICU_PATTERN = re.compile(r"\b(icu|iccu|nicu|picu|intensive care)\b", re.IGNORECASE)
PAISE = Decimal("0.01")


def money(x) -> Decimal:
    return Decimal(str(x)).quantize(PAISE, rounding=ROUND_HALF_UP)


def load_policy(path: Path = POLICY_YAML) -> dict:
    return yaml.safe_load(Path(path).read_text())


@dataclass
class ItemPayout:
    description: str
    category: str
    billed: Decimal       # after the item's share of the bill discount
    admissible: Decimal   # what the policy covers for this item (before co-payment)
    reason: str = ""      # why it was cut, in words ("" = paid in full)
    group: str = ""       # short deduction type used to total deductions by reason

    @property
    def deduction(self) -> Decimal:
        return self.billed - self.admissible


@dataclass
class PayoutResult:
    sum_insured: Decimal
    items: list[ItemPayout]
    gross_total: Decimal
    discount: Decimal
    net_billed: Decimal
    eligible_room_per_day: Decimal
    eligible_icu_per_day: Decimal
    proportion_ratio: Decimal        # 1 = no proportionate deduction
    admissible_total: Decimal
    co_payment: Decimal
    sum_insured_cap: Decimal         # amount cut because the claim exceeded the sum insured
    estimated_payout: Decimal
    deductions_by_reason: dict[str, Decimal]   # these add up to patient_pays
    caveats: list[str]                         # always shown with the estimate (from the YAML)

    @property
    def patient_pays(self) -> Decimal:
        return self.net_billed - self.estimated_payout


def _is_room(li: LineItem) -> bool:
    # Category only: "subject_to_limit" is also used for other capped items (road ambulance).
    return li.category == ItemCategory.ROOM


def _is_icu(li: LineItem) -> bool:
    # The icu category decides; the words are only a fallback when a line was read as "room".
    return li.category == ItemCategory.ICU or (li.category == ItemCategory.ROOM
                                               and bool(ICU_PATTERN.search(li.description)))


def _is_ambulance(li: LineItem, policy: dict) -> bool:
    amb = policy.get("ambulance")
    return bool(amb) and li.payable_status == PayableStatus.SUBJECT_TO_LIMIT         and li.reference_item == amb["reference_item"]


def _daily_limit(rule: dict, sum_insured: Decimal) -> Decimal:
    return min(money(sum_insured * Decimal(str(rule["pct_of_sum_insured"])) / 100),
               money(rule["max_per_day"]))


def _split(total: Decimal, parts: list[Decimal]) -> list[Decimal]:
    """Share `total` across `parts` in proportion, rounded to paise, summing exactly to `total`
    (the last part absorbs the rounding paise)."""
    whole = sum(parts, Decimal(0))
    if not parts or whole == 0:
        return [Decimal(0)] * len(parts)
    shares = [money(total * p / whole) for p in parts[:-1]]
    return shares + [total - sum(shares, Decimal(0))]


def compute_payout(bill: Bill, sum_insured: float, policy: dict | None = None) -> PayoutResult:
    policy = policy or load_policy()
    si = money(sum_insured)
    lo, hi = money(policy["sum_insured"]["min"]), money(policy["sum_insured"]["max"])
    if not lo <= si <= hi:
        raise ValueError(f"sum insured {si} is outside the policy range {lo}-{hi}")
    if any(li.payable_status is None for li in bill.line_items):
        raise ValueError("every line item needs payable_status: run the matcher first")

    room_limit = _daily_limit(policy["room_rent"], si)
    icu_limit = _daily_limit(policy["icu"], si)
    exempt = set(policy["proportionate_deduction"]["exempt_categories"])

    # 1. Share the bill discount pro-rata (factor = net / gross).
    gross = money(bill.gross_total)
    factor = (money(bill.net_payable) / gross) if gross > 0 else Decimal(1)

    billed_of = [money(money(li.amount) * factor) for li in bill.line_items]

    # 3. Room group: "Room Rent, Boarding, Nursing Expenses all inclusive" share ONE daily limit.
    #    Group = non-ICU, payable lines whose category is in room_rent.includes_categories.
    in_group = set(policy["room_rent"].get("includes_categories", ["room"]))
    group_idx = [k for k, li in enumerate(bill.line_items)
                 if li.payable_status != PayableStatus.NON_PAYABLE and li.category.value in in_group
                 and not _is_ambulance(li, policy)
                 and not _is_icu(li)]
    ward_days = sum(Decimal(str(li.quantity)) for k, li in enumerate(bill.line_items)
                    if k in group_idx and _is_room(li) and not _is_icu(li))
    if ward_days == 0 and group_idx:          # e.g. nursing billed but no ward room line
        ward_days = Decimal(bill.length_of_stay)
    group_billed = sum((billed_of[k] for k in group_idx), Decimal(0))
    group_cap = room_limit * ward_days
    group_admissible = min(group_billed, group_cap)
    group_share = _split(group_admissible, [billed_of[k] for k in group_idx])  # pro-rata, exact

    # 3b. Road ambulance (cl. 4.1.1 e): all ambulance lines together capped per hospitalisation.
    amb_idx = [k for k, li in enumerate(bill.line_items) if _is_ambulance(li, policy)]
    amb_cap = money(policy["ambulance"]["max_per_hospitalisation"]) if amb_idx else Decimal(0)
    amb_billed = sum((billed_of[k] for k in amb_idx), Decimal(0))
    amb_share = _split(min(amb_billed, amb_cap), [billed_of[k] for k in amb_idx])

    # 4 (prepared). Ratio = eligible daily limit / actual daily (room + nursing) charge.
    actual_per_day = group_billed / ward_days if ward_days else Decimal(0)
    ratio = min(Decimal(1), room_limit / actual_per_day) if actual_per_day > 0 else Decimal(1)
    apply_ratio = policy["proportionate_deduction"]["applies"] and ratio < 1

    items: list[ItemPayout] = []
    for k, li in enumerate(bill.line_items):
        billed = billed_of[k]
        reason = group = ""
        if li.payable_status == PayableStatus.NON_PAYABLE:
            admissible = Decimal(0)
            group = "Non-payable items"
            reason = f"On IRDAI non-payable list: {li.reference_item or li.description}"
        elif k in amb_idx:  # fixed cap of its own; not room-dependent, so no proportionate ratio
            admissible = amb_share[amb_idx.index(k)]
            if admissible < billed:
                group = "Ambulance above limit"
                reason = f"Road ambulance Rs {amb_billed} in total; covered up to Rs {amb_cap} per hospitalisation"
        elif k in group_idx:
            admissible = group_share[group_idx.index(k)]
            if admissible < billed:
                group = "Room rent above limit"
                reason = (f"Room + nursing Rs {money(actual_per_day)}/day together; "
                          f"eligible Rs {room_limit}/day (all inclusive)")
        elif _is_icu(li):  # ICU / ICCU line: its own limit, does not set the ratio
            # Compare what was actually charged (after discount) with the full daily limit.
            capped = money(icu_limit * Decimal(str(li.quantity)))
            admissible = min(billed, capped)
            if admissible < billed:
                group = "ICU above limit"
                reason = f"ICU charged Rs {money(billed / Decimal(str(li.quantity)))}/day; eligible Rs {icu_limit}/day"
        elif apply_ratio and li.category.value not in exempt:
            admissible = money(billed * ratio)
            group = "Proportionate deduction"
            reason = f"Room rent above limit: paid at {ratio:.2%} of the billed amount"
        else:
            admissible = billed
        items.append(ItemPayout(li.description, li.category.value, billed, admissible, reason, group))

    admissible_total = sum((i.admissible for i in items), Decimal(0))
    co_pay = money(admissible_total * Decimal(str(policy["co_payment_pct"])) / 100)
    after_copay = admissible_total - co_pay
    payout = min(after_copay, si)

    by_reason: dict[str, Decimal] = {}
    for i in items:
        if i.deduction > 0:
            by_reason[i.group] = by_reason.get(i.group, Decimal(0)) + i.deduction
    net_billed = sum((i.billed for i in items), Decimal(0))
    discount = gross - net_billed  # nobody pays this, so it is not a "deduction"
    if co_pay > 0:
        by_reason["Co-payment"] = co_pay
    if after_copay > payout:
        by_reason["Above sum insured"] = after_copay - payout

    return PayoutResult(
        sum_insured=si, items=items, gross_total=gross, discount=discount, net_billed=net_billed,
        eligible_room_per_day=room_limit, eligible_icu_per_day=icu_limit, proportion_ratio=ratio,
        admissible_total=admissible_total, co_payment=co_pay, sum_insured_cap=after_copay - payout,
        estimated_payout=payout, deductions_by_reason=by_reason,
        caveats=list(policy.get("report_caveats", [])),
    )
