"""Glue: file -> text -> masked text -> validated Bill.

Later weekends add matching, payout and explanations to this same function, so the
API (Weekend 8) only ever calls run_pipeline().
"""
from dataclasses import dataclass
from pathlib import Path

from claimcheck.extract import ExtractionResult, extract_bill
from claimcheck.llm import LLMClient
from claimcheck.match import Matcher
from claimcheck.payout import PayoutResult, compute_payout
from claimcheck.pii import mask_pii
from claimcheck.text_extract import extract_text


@dataclass
class PipelineResult:
    extraction: ExtractionResult
    pages: int
    ocr_pages: int
    pii_masked: dict[str, int]
    payout: PayoutResult | None = None


def run_pipeline(path: str | Path, llm: LLMClient, matcher: Matcher | None = None,
                 sum_insured: float | None = None) -> PipelineResult:
    raw = extract_text(path)
    masked = mask_pii(raw.text)
    extraction = extract_bill(masked.text, llm)
    if matcher:  # label every line: payable / non-payable / subject to room limit
        for li in extraction.bill.line_items:
            m = matcher.match(li.description, li.category)
            li.payable_status, li.reference_item = m.status, m.reference_item
    payout = None
    if matcher and sum_insured:  # money needs statuses, so only after matching
        payout = compute_payout(extraction.bill, sum_insured)
    return PipelineResult(extraction=extraction, pages=raw.pages, ocr_pages=raw.ocr_pages,
                          pii_masked=masked.counts, payout=payout)
