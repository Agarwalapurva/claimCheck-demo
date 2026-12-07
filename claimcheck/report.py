"""The claim report: what the API returns once a bill is processed.

Plain data (Pydantic models), built from the pipeline result, the payout and the
explanations. It contains no patient name or raw bill text: only line items, money,
reasons, citations, warnings and caveats.
"""
from decimal import Decimal

from pydantic import BaseModel

from claimcheck.citations import NOT_FOUND
from claimcheck.explain import Explanation, collect_deductions, template
from claimcheck.payout import PayoutResult
from claimcheck.pipeline import PipelineResult

DISCLAIMER = "Estimate only, not a claim decision. Your insurer decides the claim under your policy."


class LineOut(BaseModel):
    description: str
    category: str
    billed: Decimal
    admissible: Decimal
    status: str               # payable / non_payable / subject_to_limit
    reason: str = ""


class Citation(BaseModel):
    clause_id: str
    quote: str


class DeductionOut(BaseModel):
    kind: str
    item: str
    amount: Decimal
    explanation: str
    citation: Citation | None  # None -> shown as "Not found in policy wording"
    cited: str


class Processing(BaseModel):
    pages: int
    ocr_pages: int
    llm_attempts: int
    tokens: int
    latency_ms: float


class ClaimReport(BaseModel):
    sum_insured: Decimal
    billed: Decimal
    estimated_payout: Decimal
    you_pay: Decimal
    lines: list[LineOut]
    deductions: list[DeductionOut]
    deductions_by_reason: dict[str, Decimal]
    warnings: list[str]
    caveats: list[str]
    disclaimer: str = DISCLAIMER
    processing: Processing


def _deduction(e: Explanation) -> DeductionOut:
    ok = bool(e.citation and e.citation.ok)
    return DeductionOut(kind=e.deduction.kind, item=e.deduction.item, amount=e.deduction.amount,
                        explanation=e.text,
                        citation=Citation(clause_id=e.citation.clause_id, quote=e.citation.quote) if ok else None,
                        cited=e.cited)


def build_report(result: PipelineResult, payout: PayoutResult,
                 explanations: list[Explanation] | None, latency_ms: float) -> ClaimReport:
    bill = result.extraction.bill
    if explanations is None:  # no policy clauses available: plain template sentences, no quotes
        deductions = [DeductionOut(kind=d.kind, item=d.item, amount=d.amount, explanation=template(d),
                                   citation=None, cited=NOT_FOUND) for d in collect_deductions(bill, payout)]
    else:
        deductions = [_deduction(e) for e in explanations]
    lines = [LineOut(description=li.description, category=li.category.value, billed=it.billed,
                     admissible=it.admissible, status=li.payable_status.value, reason=it.reason)
             for li, it in zip(bill.line_items, payout.items)]
    ex = result.extraction
    return ClaimReport(
        sum_insured=payout.sum_insured, billed=payout.net_billed, estimated_payout=payout.estimated_payout,
        you_pay=payout.patient_pays, lines=lines, deductions=deductions,
        deductions_by_reason=payout.deductions_by_reason, warnings=list(ex.warnings),
        caveats=payout.caveats,
        processing=Processing(pages=result.pages, ocr_pages=result.ocr_pages, llm_attempts=ex.attempts,
                              tokens=ex.total_tokens, latency_ms=round(latency_ms, 1)))
