"""Public demo (Gradio), deployed as a Hugging Face Space from the Dockerfile's `demo` target.

Pick a synthetic sample bill or upload one, enter the sum insured, and see each line's
status, the payout breakdown and the cited explanations. Runs the same processor as the
worker (OCR -> PII masking -> LLM extraction -> matching -> payout -> explanations), in
process, without the database: one claim at a time.

Protecting a free LLM quota on a public page:
  * results for sample bills are cached (same bill + sum insured = no new LLM call)
  * at most DEMO_MAX_RUNS_PER_DAY live runs per UTC day (default 40)
Privacy: uploads are deleted right after processing and Gradio's cache is cleared every
10 minutes; nothing is logged about the bill.

Policy clauses (private text): CLAUSES_FILE if it exists, else downloaded at startup from the
private Hugging Face dataset HF_CLAUSES_REPO using HF_TOKEN. Without them, explanations fall
back to template sentences ("Not found in policy wording").

Run locally:  python -m claimcheck.demo      (needs requirements-demo.txt, GROQ_API_KEY)
"""
import os
import threading
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Callable

from claimcheck.claims import Processor
from claimcheck.extract import ExtractionError
from claimcheck.llm import LLMUnavailableError
from claimcheck.report import ClaimReport

ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT / "demo" / "samples"
CLAUSES_NAME = "arogya_sanjeevani_new_india.json"
ALLOWED = {".pdf", ".png", ".jpg", ".jpeg"}
MAX_BYTES = 10 * 1024 * 1024

# Synthetic bills from scripts/generate_bills.py (held-out bills 21, 34, 26, 23), with the
# sum insured each was generated for.
SAMPLES: dict[str, tuple[str, int]] = {
    "Digital bill, 47 lines, general ward": ("digital_simple_47_items.pdf", 100000),
    "Digital bill with an ICU stay": ("digital_icu_stay.pdf", 500000),
    "Digital bill, day-wise layout, 42 lines": ("digital_dated_42_items.pdf", 200000),
    "Scanned bill (read with OCR)": ("scanned_bill.pdf", 100000),
}

NOTICE = """**Demo with synthetic bills. Do not upload real medical bills.**
The sample bills are generated with fake patients and hospitals. Uploaded files are sent
(with names and IDs masked) to a third-party LLM to be read, then deleted.
Results are estimates for the IRDAI Arogya Sanjeevani policy, not a claim decision."""

STATUS_LABEL = {"payable": "Covered", "non_payable": "Not payable", "subject_to_limit": "Capped"}


class DemoError(Exception):
    """A message that is safe and useful to show to the visitor."""


def inr(amount) -> str:
    """Indian digit grouping: 158221.5 -> 'Rs 1,58,221.50'."""
    d = Decimal(str(amount)).quantize(Decimal("0.01"))
    sign, d = ("-", -d) if d < 0 else ("", d)
    whole, frac = f"{d:.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        whole = ",".join(([head] if head else []) + groups + [tail])
    return f"{sign}Rs {whole}.{frac}"


def fetch_clauses(env=os.environ, download: Callable | None = None) -> Path | None:
    """Path to the policy clause file, downloading it from a private HF dataset if needed."""
    local = env.get("CLAUSES_FILE")
    if local and Path(local).exists():
        return Path(local)
    repo = env.get("HF_CLAUSES_REPO")
    if not repo:
        return None
    if download is None:
        from huggingface_hub import hf_hub_download as download
    path = Path(download(repo_id=repo, filename=CLAUSES_NAME, repo_type="dataset", token=env.get("HF_TOKEN")))
    return path if path.exists() else None


class DemoRunner:
    """Runs the processor with a result cache for samples and a daily cap on live runs."""

    def __init__(self, processor: Processor, max_runs_per_day: int = 40,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 si_range: tuple[int, int] = (50000, 1000000)):
        self.processor, self.max_runs, self.clock, self.si_range = processor, max_runs_per_day, clock, si_range
        self.cache: dict[tuple[str, int], ClaimReport] = {}
        self.day, self.runs = None, 0
        self.lock = threading.Lock()

    def _check_si(self, sum_insured) -> int:
        try:
            si = int(sum_insured)
        except (TypeError, ValueError):
            raise DemoError("Enter the sum insured in rupees, for example 300000.")
        lo, hi = self.si_range
        if not lo <= si <= hi:
            raise DemoError(f"Arogya Sanjeevani sum insured is between {inr(lo)} and {inr(hi)}.")
        return si

    def _take_run(self) -> None:
        with self.lock:
            today = self.clock().date()
            if today != self.day:
                self.day, self.runs = today, 0
            if self.runs >= self.max_runs:
                raise DemoError("The demo's daily limit of live runs is used up (it protects a free LLM "
                                "quota). Sample bills already run today still work; please try again tomorrow.")
            self.runs += 1

    def _process(self, path: Path, si: int) -> ClaimReport:
        self._take_run()
        try:
            return self.processor(path, si)
        except ExtractionError:
            raise DemoError("The bill could not be read reliably. Try a clearer scan or a digital PDF.")
        except LLMUnavailableError:
            raise DemoError("The reading service is busy or its free quota is used up. Please try later.")

    def run_sample(self, name: str, sum_insured) -> ClaimReport:
        if name not in SAMPLES:
            raise DemoError("Pick a sample bill or upload a file.")
        si = self._check_si(sum_insured)
        key = (name, si)
        if key not in self.cache:
            self.cache[key] = self._process(SAMPLES_DIR / SAMPLES[name][0], si)
        return self.cache[key]

    def run_upload(self, path, sum_insured) -> ClaimReport:
        path = Path(path)
        if not path.exists():                  # already processed and deleted
            raise DemoError("Please upload the file again (uploads are deleted after each run), "
                            "or remove it to use a sample bill.")
        try:
            if path.suffix.lower() not in ALLOWED:
                raise DemoError("Upload a PDF, PNG or JPG file.")
            if path.stat().st_size > MAX_BYTES:
                raise DemoError("The file is larger than 10 MB.")
            return self._process(path, self._check_si(sum_insured))
        finally:
            path.unlink(missing_ok=True)       # never keep an uploaded bill


def render(report: ClaimReport) -> tuple[str, list[list[str]], str]:
    """Report -> (summary markdown, line table rows, explanations markdown)."""
    p = report.processing
    out = [f"### Insurance pays (estimate): {inr(report.estimated_payout)}",
           f"**Billed:** {inr(report.billed)} &nbsp;·&nbsp; **You pay:** {inr(report.you_pay)} "
           f"&nbsp;·&nbsp; **Sum insured:** {inr(report.sum_insured)}", "", "**Why you pay that amount:**"]
    out += [f"- {reason}: {inr(amount)}" for reason, amount in report.deductions_by_reason.items()] or ["- Nothing deducted"]
    if report.warnings:
        out += ["", "**Please check:**"] + [f"- {w}" for w in report.warnings]
    if report.caveats:
        out += ["", "**Not modelled in this estimate:**"] + [f"- {c}" for c in report.caveats]
    out += ["", f"_{report.disclaimer}_",
            f"<sub>{p.pages} page(s), {p.ocr_pages} read with OCR, {p.latency_ms / 1000:.0f} s, "
            f"{p.tokens} LLM tokens to read the bill.</sub>"]

    rows = [[li.description, li.category, inr(li.billed), inr(li.admissible),
             STATUS_LABEL.get(li.status, li.status), li.reason] for li in report.lines]

    if not report.deductions:
        explained = "Nothing was deducted."
    else:
        parts = []
        for d in report.deductions:
            parts.append(f"**{d.item}** · {d.kind} · {inr(d.amount)}\n\n{d.explanation}\n")
            if d.citation:
                parts.append(f"> Policy clause **{d.citation.clause_id}**: “{d.citation.quote}”\n")
            else:
                parts.append(f"> _{d.cited}_\n")
        explained = "\n".join(parts)
    return "\n".join(out), rows, explained


def build_ui(runner: DemoRunner, has_clauses: bool):
    import gradio as gr

    def go(sample, upload, sum_insured):
        try:
            report = runner.run_upload(upload, sum_insured) if upload else runner.run_sample(sample, sum_insured)
        except DemoError as e:
            raise gr.Error(str(e))
        return render(report)

    def pick(sample):
        return SAMPLES[sample][1] if sample in SAMPLES else gr.update()

    with gr.Blocks(title="ClaimCheck demo", delete_cache=(600, 600)) as ui:
        gr.Markdown("# ClaimCheck: what will Arogya Sanjeevani pay for this hospital bill?")
        gr.Markdown(NOTICE)
        if not has_clauses:
            gr.Markdown("_Policy clauses are not loaded here, so explanations use plain sentences without quotes._")
        with gr.Row():
            with gr.Column(scale=2):
                first = next(iter(SAMPLES))
                sample = gr.Dropdown(list(SAMPLES), value=first, label="Sample bill (synthetic)")
                upload = gr.File(label="...or upload a synthetic bill (PDF, PNG, JPG, max 10 MB)",
                                 file_types=sorted(ALLOWED), type="filepath")
            with gr.Column(scale=1):
                si = gr.Number(value=SAMPLES[first][1], label="Sum insured (Rs)", precision=0,
                               minimum=runner.si_range[0], maximum=runner.si_range[1], step=50000)
                button = gr.Button("Estimate payout", variant="primary")
        gr.Markdown("A live run takes about 30–60 seconds (OCR, LLM reading, matching, payout, cited explanations).")
        summary = gr.Markdown()
        with gr.Tab("Line items"):
            table = gr.Dataframe(headers=["Item", "Category", "Billed", "Covered", "Status", "Reason"],
                                 wrap=True, interactive=False)
        with gr.Tab("Explanations with policy citations"):
            explanations = gr.Markdown()
        sample.change(pick, sample, si)
        button.click(go, [sample, upload, si], [summary, table, explanations])
        gr.Markdown("Code, architecture and evaluation: [github.com/Agarwalapurva/claimcheck-demo]"
                    "(https://github.com/Agarwalapurva/claimcheck-demo)")
    return ui


def main() -> None:
    import logging

    from dotenv import load_dotenv

    from claimcheck.api import build_processor
    from claimcheck.payout import load_policy
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.INFO)
    clauses = fetch_clauses()
    if clauses:
        os.environ["CLAUSES_FILE"] = str(clauses)   # build_processor reads it
    rng = load_policy()["sum_insured"]
    runner = DemoRunner(build_processor(), int(os.environ.get("DEMO_MAX_RUNS_PER_DAY", 40)),
                        si_range=(rng["min"], rng["max"]))
    ui = build_ui(runner, has_clauses=clauses is not None)
    ui.queue(default_concurrency_limit=1, max_size=20).launch(
        server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))


if __name__ == "__main__":
    main()
