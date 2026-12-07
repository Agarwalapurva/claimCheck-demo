"""Tests for harder bills (layouts, scans), patient-ID masking and the evaluation scorer."""
import copy
import json
import random

import pytest
from faker import Faker

from claimcheck.pii import mask_pii
from claimcheck.text_extract import extract_text, find_tesseract
from scripts.evaluate_pipeline import align, score_bill, summarise
from scripts.generate_bills import LAYOUTS, load_non_payable, make_bill, make_scanned, write_pdf
from tests.test_generator import ROOT

NONPAY = load_non_payable(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")


@pytest.fixture
def bill():
    Faker.seed(5)
    return make_bill(1, random.Random(5), Faker("en_IN"), NONPAY)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_layout_renders_all_items(bill, layout, tmp_path):
    pdf = tmp_path / "b.pdf"
    write_pdf(bill, pdf, layout, random.Random(1))
    text = extract_text(pdf).text
    assert all(li.description in text for li in bill.line_items)
    assert ("Sub Total" in text) == (layout == "sectioned")


@pytest.mark.skipif(find_tesseract() is None, reason="Tesseract OCR not installed")
def test_scanned_bill_has_no_text_layer_and_needs_ocr(bill, tmp_path):
    pdf = tmp_path / "b.pdf"
    write_pdf(bill, pdf, "simple", random.Random(1))
    make_scanned(pdf, random.Random(2))
    out = extract_text(pdf)
    assert out.ocr_pages == out.pages >= 1
    # OCR garbles some labels and grid lines, but the amounts must come through
    found = sum(f"{li.amount:,.2f}" in out.text for li in bill.line_items)
    assert found / len(bill.line_items) >= 0.9


def test_patient_id_and_mobile_are_masked():
    out = mask_pii("Final Bill No: IPD/2026/00003 UHID843053\nPatient Name: Gautam Y   Mobile: 9401796988")
    assert "843053" not in out.text and "9401796988" not in out.text and "Gautam" not in out.text
    assert "IPD/2026/00003" in out.text  # the bill number is not personal data


def truth_dict(bill):
    return bill.model_dump(mode="json")


def test_perfect_prediction_scores_perfectly(bill):
    t = truth_dict(bill)
    s = summarise([{**score_bill(t, copy.deepcopy(t)), "latency_ms": 1000, "tokens": 100, "attempts": 1}])
    for k in ("item_recall", "item_precision", "amount_exact", "totals_exact",
              "bills_fully_correct", "non_payable_f1"):
        assert s[k] == 1.0, k


def test_missing_item_and_wrong_amount_are_penalised(bill):
    t = truth_dict(bill)
    p = copy.deepcopy(t)
    p["line_items"].pop()                       # LLM skipped a line
    p["line_items"][1]["amount"] += 100         # and misread an amount
    s = score_bill(t, p)
    assert s["matched"] == s["truth_items"] - 1
    assert s["amount_exact"] < s["matched"]
    assert s["bill_perfect"] == 0


def test_alignment_handles_repeated_daywise_lines():
    t = [{"description": "INJ PCM 1G IV", "amount": 300.0}] * 3
    p = [{"description": "INJ PCM 1G IV", "amount": 300.0}] * 2
    pairs = align(t, p)
    assert sum(1 for _, x in pairs if x) == 2  # each extracted line used only once


def test_failed_extraction_counts_as_zero(bill):
    s = summarise([score_bill(truth_dict(bill), None)])
    assert s["extraction_success_rate"] == 0.0 and s["item_recall"] == 0.0


# --- LLM client edge cases (no network: _post is replaced by canned responses) ---
import httpx

from claimcheck.extract import ExtractionError, extract_bill
from claimcheck.llm import GroqClient, LLMAuthError, LLMResponse, LLMUnavailableError


class CannedGroq(GroqClient):
    def __init__(self, response: httpx.Response):
        super().__init__(api_key="test")
        self.response = response

    def _post(self, system, user):
        return self.response


def test_groq_json_validate_failure_is_returned_not_raised():
    resp = httpx.Response(400, json={"error": {"code": "json_validate_failed",
                                               "failed_generation": '{"bill_number": '}})
    out = CannedGroq(resp).complete_json("s", "u")
    assert out.finish_reason == "invalid_json" and out.text == '{"bill_number": '


def test_groq_bad_key_raises_auth_error():
    with pytest.raises(LLMAuthError):
        CannedGroq(httpx.Response(401, json={"error": {"code": "invalid_api_key"}})).complete_json("s", "u")


def test_groq_optional_tuning_knobs(monkeypatch):
    monkeypatch.delenv("GROQ_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("GROQ_MAX_TOKENS", raising=False)
    payload = CannedGroq(httpx.Response(200))._payload("s", "u")  # tuned defaults
    assert payload["reasoning_effort"] == "low" and payload["max_completion_tokens"] == 16000
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "none")
    monkeypatch.setenv("GROQ_MAX_TOKENS", "8000")
    payload = CannedGroq(httpx.Response(200))._payload("s", "u")
    assert "reasoning_effort" not in payload and payload["max_completion_tokens"] == 8000


class ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def complete_json(self, system, user):
        self.prompts.append(user)
        return self.replies.pop(0)


def test_cut_off_answer_gets_specific_feedback_and_retry(bill):
    good = json.dumps(truth_dict(bill))
    llm = ScriptedLLM([LLMResponse(text=good[:50], model="f", finish_reason="length"),
                       LLMResponse(text=good, model="f")])
    assert extract_bill("text", llm).attempts == 2
    assert "cut off" in llm.prompts[1]


def test_extraction_error_keeps_last_reply():
    llm = ScriptedLLM([LLMResponse(text="{}", model="f") for _ in range(3)])
    with pytest.raises(ExtractionError) as e:
        extract_bill("text", llm)
    assert e.value.last_reply == "{}"


def test_groq_network_failure_becomes_unavailable(monkeypatch):
    monkeypatch.setattr("claimcheck.llm.time.sleep", lambda s: None)  # don't actually wait

    class Offline(GroqClient):
        def _post(self, system, user):
            raise httpx.ConnectError("getaddrinfo failed")

    with pytest.raises(LLMUnavailableError):
        Offline(api_key="test").complete_json("s", "u")


def test_groq_quota_exhausted_becomes_unavailable(monkeypatch):
    monkeypatch.setattr("claimcheck.llm.time.sleep", lambda s: None)
    with pytest.raises(LLMUnavailableError):
        CannedGroq(httpx.Response(429, headers={"retry-after": "1"}, text="TPD")).complete_json("s", "u")


def test_payout_scoring_exact_when_extraction_is_perfect(bill):
    t = truth_dict(bill)
    row = score_bill(t, copy.deepcopy(t), sum_insured=300000)
    assert row["payout_exact"] == 1 and row["payout_abs_error"] == 0
    s = summarise([{**row, "latency_ms": 1, "tokens": 1, "attempts": 1}])
    assert s["payout_exact"] == 1.0 and s["payout_mean_abs_error_rs"] == 0


def test_payout_scoring_measures_rupee_cost_of_a_missed_non_payable(bill):
    """If the matcher misses a non-payable item, the estimate pays it: the error is visible in rupees."""
    t = truth_dict(bill)
    pred = copy.deepcopy(t)
    k = next(i for i, li in enumerate(pred["line_items"]) if li["payable_status"] == "non_payable")
    pred["line_items"][k]["payable_status"] = "payable"
    row = score_bill(t, pred, sum_insured=1000000)
    assert row["payout_exact"] == 0 and row["payout_abs_error"] > 0
    assert row["payout_got"] > row["payout_expected"]   # we would over-promise the patient


def test_eval_counts_quota_stop_as_pending_and_resume_finishes(tmp_path, monkeypatch):
    """A quota error mid-run leaves bills 'pending' (not failures); --resume runs only those."""
    import json as _json
    import sys as _sys
    from types import SimpleNamespace

    import scripts.evaluate_pipeline as ev
    from claimcheck.extract import ExtractionResult
    from claimcheck.schemas import Bill

    data = tmp_path / "data"
    data.mkdir()
    for i in range(1, 4):  # three answer-key files; the fake pipeline returns them as "extracted"
        Faker.seed(i)
        b = make_bill(i, random.Random(i), Faker("en_IN"), NONPAY)
        (data / f"bill_{i:04d}.json").write_text(_json.dumps(
            {**b.model_dump(mode="json"), "_meta": {"layout": "simple", "scanned": False, "sum_insured": 300000}}))

    calls = []

    def fake_pipeline(pdf, llm, matcher):
        calls.append(pdf.stem)
        if quota_exhausted and pdf.stem == "bill_0002":
            raise LLMUnavailableError("Groq rate limit: TPD")
        bill = Bill.model_validate(_json.loads(pdf.with_suffix(".json").read_text()))
        return SimpleNamespace(extraction=ExtractionResult(bill=bill, attempts=1, calls=[]), ocr_pages=0)

    monkeypatch.setattr(ev, "run_pipeline", fake_pipeline)
    monkeypatch.setattr(ev, "get_client", lambda provider: SimpleNamespace(model="fake"))
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    argv = ["x", "--n", "3", "--no-embed", "--data", str(data), "--tag", "t"]
    result_file = tmp_path / "eval" / "results" / "pipeline_groq_bm25_t.json"

    quota_exhausted = True
    monkeypatch.setattr(_sys, "argv", argv)
    ev.main()
    first = _json.loads(result_file.read_text())
    assert first["pending"] == ["bill_0002.json", "bill_0003.json"]
    assert first["failures"] == [] and first["overall"]["bills"] == 1   # not counted as failures

    quota_exhausted = False
    calls.clear()
    monkeypatch.setattr(_sys, "argv", argv + ["--resume"])
    ev.main()
    final = _json.loads(result_file.read_text())
    assert calls == ["bill_0002", "bill_0003"]                          # bill 1 was not re-run
    assert final["pending"] == [] and final["overall"]["bills"] == 3
    assert final["overall"]["extraction_success_rate"] == 1.0


def test_eval_resume_refuses_if_settings_changed(tmp_path, monkeypatch):
    import json as _json
    import sys as _sys
    from types import SimpleNamespace

    import scripts.evaluate_pipeline as ev
    out = tmp_path / "eval" / "results"
    out.mkdir(parents=True)
    (out / "pipeline_groq_bm25_t.json").write_text(_json.dumps({"settings": {"prompt_sha": "old"}, "bills": [],
                                                               "failures": []}))
    data = tmp_path / "data"
    data.mkdir()
    (data / "bill_0001.json").write_text("{}")
    monkeypatch.setattr(ev, "get_client", lambda provider: SimpleNamespace(model="fake"))
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(_sys, "argv", ["x", "--n", "1", "--no-embed", "--data", str(data), "--tag", "t", "--resume"])
    with pytest.raises(SystemExit, match="settings changed"):
        ev.main()


class SequenceGroq(GroqClient):
    """Returns canned responses in order (no network)."""
    def __init__(self, responses):
        super().__init__(api_key="test")
        self.responses = list(responses)

    def _post(self, system, user):
        return self.responses.pop(0)


OK_REPLY = httpx.Response(200, json={"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                                     "usage": {}})


def test_per_minute_limit_waits_the_time_groq_asks_for_then_continues(monkeypatch):
    slept = []
    monkeypatch.setattr("claimcheck.llm.time.sleep", slept.append)
    tpm = httpx.Response(429, text='{"error":{"message":"... tokens per minute (TPM) ... Please try again in 19.1625s."}}')
    out = SequenceGroq([tpm, OK_REPLY]).complete_json("s", "u")
    assert out.text == "{}"
    assert slept == [pytest.approx(20.1625)]           # Groq's own wait + 1 s, not a blind 2 s


def test_daily_limit_stops_at_once_instead_of_waiting(monkeypatch):
    slept = []
    monkeypatch.setattr("claimcheck.llm.time.sleep", slept.append)
    tpd = httpx.Response(429, text='{"error":{"message":"... tokens per day (TPD) ... Please try again in 16m24.5s."}}')
    with pytest.raises(LLMUnavailableError):
        SequenceGroq([tpd]).complete_json("s", "u")
    assert slept == []                                  # 16 minutes per bill would be pointless


def test_eval_saves_to_the_right_file_even_with_failures(tmp_path, monkeypatch):
    """Regression: printing failures once overwrote the results file name."""
    import json as _json
    import sys as _sys
    from types import SimpleNamespace

    import scripts.evaluate_pipeline as ev
    data = tmp_path / "data"
    data.mkdir()
    Faker.seed(1)
    b = make_bill(1, random.Random(1), Faker("en_IN"), NONPAY)
    (data / "bill_0001.json").write_text(_json.dumps({**b.model_dump(mode="json"), "_meta": {
        "layout": "simple", "scanned": False, "sum_insured": 300000}}))

    def failing(pdf, llm, matcher):
        raise ValueError("bad bill")

    monkeypatch.setattr(ev, "run_pipeline", failing)
    monkeypatch.setattr(ev, "get_client", lambda provider: SimpleNamespace(model="fake"))
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(_sys, "argv", ["x", "--n", "1", "--no-embed", "--data", str(data), "--tag", "t"])
    ev.main()
    saved = sorted(p.name for p in (tmp_path / "eval" / "results").glob("*.json"))
    assert saved == ["pipeline_groq_bm25_t.json"]


def test_days_warning_metrics():
    rows = [{"truth_items": 1, "failed": 0, "matched": 1, "pred_items": 1, "latency_ms": 1, "tokens": 1, "attempts": 1,
             "payout_expected": 100.0, "payout_got": g, "payout_abs_error": abs(g - 100), "payout_exact": int(g == 100),
             "days_rechecked": rr, "days_flag": f}
            for g, rr, f in [(100, 0, 0), (90, 1, 1), (100, 1, 0), (80, 0, 0)]]
    s = summarise(rows)
    assert s["days_reread_rate"] == 0.5 and s["days_warning_rate"] == 0.25
    assert s["days_warning_precision"] == 1.0      # the one warned bill really was wrong
    assert s["payout_errors_warned"] == 0.5        # 1 of the 2 wrong bills was warned
