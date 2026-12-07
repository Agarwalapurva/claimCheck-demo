"""Demo logic without Gradio: money format, sample cache, daily cap, upload deletion, rendering."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from claimcheck.demo import SAMPLES, SAMPLES_DIR, DemoError, DemoRunner, fetch_clauses, inr, render
from claimcheck.extract import ExtractionError
from claimcheck.llm import LLMUnavailableError
from claimcheck.report import Citation, DeductionOut, LineOut
from tests.test_api import tiny_report


@pytest.mark.parametrize("amount, text", [
    (0, "Rs 0.00"), (999, "Rs 999.00"), (1000, "Rs 1,000.00"), (158221.5, "Rs 1,58,221.50"),
    (Decimal("10000000"), "Rs 1,00,00,000.00"), (-2500, "-Rs 2,500.00"),
])
def test_indian_rupee_format(amount, text):
    assert inr(amount) == text


def counting_processor(calls):
    def run(path, si):
        calls.append((path.name, si))
        return tiny_report()
    return run


def test_samples_exist_and_repeat_runs_are_cached():
    assert all((SAMPLES_DIR / f).exists() for f, _ in SAMPLES.values())
    calls = []
    runner = DemoRunner(counting_processor(calls))
    name = next(iter(SAMPLES))
    runner.run_sample(name, 300000)
    runner.run_sample(name, 300000)            # cached: no second LLM run
    runner.run_sample(name, 200000)            # different sum insured: new run
    assert len(calls) == 2 and runner.runs == 2


def test_daily_cap_blocks_live_runs_then_resets_next_day():
    now = [datetime(2026, 12, 8, 10, tzinfo=timezone.utc)]
    runner = DemoRunner(counting_processor([]), max_runs_per_day=1, clock=lambda: now[0])
    first, second = list(SAMPLES)[:2]
    runner.run_sample(first, 300000)
    with pytest.raises(DemoError, match="daily limit"):
        runner.run_sample(second, 300000)
    runner.run_sample(first, 300000)           # cached results still work at the cap
    now[0] += timedelta(days=1)
    runner.run_sample(second, 300000)          # new day, new budget


@pytest.mark.parametrize("si", [10000, 5000000, "abc"])
def test_sum_insured_outside_policy_range_is_rejected(si):
    with pytest.raises(DemoError):
        DemoRunner(counting_processor([])).run_sample(next(iter(SAMPLES)), si)


def test_upload_is_deleted_after_success_and_after_failure(tmp_path):
    ok = tmp_path / "bill.pdf"
    ok.write_bytes(b"%PDF fake")
    DemoRunner(counting_processor([])).run_upload(ok, 300000)
    assert not ok.exists()

    def broken(path, si):
        raise ExtractionError("totals do not add up", last_reply="{...}")
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF fake")
    with pytest.raises(DemoError, match="could not be read") as e:
        DemoRunner(broken).run_upload(bad, 300000)
    assert "totals" not in str(e.value) and not bad.exists()    # no internal details shown
    with pytest.raises(DemoError, match="upload the file again"):
        DemoRunner(broken).run_upload(bad, 300000)              # second click after deletion


def test_wrong_file_type_is_rejected_and_deleted(tmp_path):
    f = tmp_path / "bill.docx"
    f.write_bytes(b"x")
    with pytest.raises(DemoError, match="PDF, PNG or JPG"):
        DemoRunner(counting_processor([])).run_upload(f, 300000)
    assert not f.exists()


def test_llm_outage_does_not_use_up_a_cache_entry():
    def down(path, si):
        raise LLMUnavailableError("quota")
    runner = DemoRunner(down)
    with pytest.raises(DemoError, match="busy"):
        runner.run_sample(next(iter(SAMPLES)), 300000)
    assert runner.cache == {}


def test_render_shows_money_statuses_and_citations():
    r = tiny_report().model_copy(update={
        "billed": Decimal(1000), "estimated_payout": Decimal(855), "you_pay": Decimal(145),
        "deductions_by_reason": {"Non-payable items": Decimal(100), "Co-payment": Decimal(45)},
        "lines": [LineOut(description="Gloves", category="consumables", billed=Decimal(100),
                          admissible=Decimal(0), status="non_payable", reason="List I")],
        "deductions": [
            DeductionOut(kind="Non-payable items", item="Gloves", amount=Decimal(100), explanation="Not covered.",
                         citation=Citation(clause_id="Annexure A List I #56", quote="Gloves"), cited="Annexure A List I #56"),
            DeductionOut(kind="Co-payment", item="Co-payment", amount=Decimal(45), explanation="5% co-pay.",
                         citation=None, cited="Not found in policy wording")]})
    summary, rows, explained = render(r)
    assert "Rs 855.00" in summary and "Co-payment: Rs 45.00" in summary
    assert rows == [["Gloves", "consumables", "Rs 100.00", "Rs 0.00", "Not payable", "List I"]]
    assert "Annexure A List I #56" in explained and "Not found in policy wording" in explained


def test_clauses_come_from_local_file_or_private_dataset(tmp_path):
    local = tmp_path / "c.json"
    local.write_text("[]", encoding="utf-8")
    assert fetch_clauses({"CLAUSES_FILE": str(local)}) == local
    assert fetch_clauses({}) is None
    seen = {}

    def fake_download(**kw):
        seen.update(kw)
        return str(local)
    assert fetch_clauses({"HF_CLAUSES_REPO": "me/clauses", "HF_TOKEN": "t"}, fake_download) == local
    assert seen["repo_type"] == "dataset" and seen["token"] == "t"
