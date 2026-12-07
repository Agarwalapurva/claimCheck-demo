"""Generate synthetic itemised hospital bills with known ground truth.

Each bill is written twice:
  data/synthetic/bill_0001.pdf   -> what the pipeline reads
  data/synthetic/bill_0001.json  -> the correct answer (validated Bill schema)

All names, hospitals and amounts are fictional. Non-payable items come from
data/reference/irdai_non_payable_items.csv, using varied aliases so that matching
items to the reference list is a real task, not an exact string lookup.

Usage:
  python scripts/generate_bills.py --n 50 --seed 7
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from faker import Faker
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claimcheck.schemas import Bill, ItemCategory, LineItem, PayableStatus  # noqa: E402
from claimcheck.match import load_limited_cover  # noqa: E402

LIMITED_COVER = load_limited_cover()  # List I items the policy still covers up to a cap

SUM_INSURED_CHOICES = [100000, 200000, 300000, 500000, 1000000]
ICU_NAMES = ["ICU Charges", "ICU Bed Charges", "ICCU Charges", "Intensive Care Unit Charges"]
ICU_RATE = (6000, 15000)
ROOM_TYPES = {"General Ward": (1500, 3000), "Semi-Private": (3500, 6000),
              "Private": (6000, 10000), "Deluxe": (10000, 16000)}
INVESTIGATIONS = [("Complete Blood Count (CBC)", 350, 600), ("Liver Function Test", 700, 1200),
                  ("Kidney Function Test", 600, 1100), ("X-Ray Chest PA View", 400, 800),
                  ("USG Whole Abdomen", 1200, 2500), ("CT Scan Abdomen", 4500, 9000),
                  ("ECG", 250, 500), ("Blood Sugar (Random)", 100, 250)]
PHARMACY = [("Inj. Ceftriaxone 1g", 60, 120), ("Tab. Pantoprazole 40mg", 8, 20),
            ("IV Normal Saline 500ml", 40, 90), ("Inj. Paracetamol 1g", 80, 200),
            ("Inj. Ondansetron 4mg", 20, 60), ("Tab. Azithromycin 500mg", 20, 45)]
# How pharmacy software often prints the same medicines
PHARMACY_SHORT = {"Inj. Ceftriaxone 1g": "INJ CEFTRIAX 1GM", "Tab. Pantoprazole 40mg": "TAB PAN 40",
                  "IV Normal Saline 500ml": "NS 500ML IVF", "Inj. Paracetamol 1g": "INJ PCM 1G IV",
                  "Inj. Ondansetron 4mg": "INJ ONDEM 4MG", "Tab. Azithromycin 500mg": "TAB AZEE 500"}
LAYOUTS = ["simple", "sectioned", "dated"]
SECTION_TITLES = {"room": "ROOM & NURSING", "icu": "ROOM & NURSING", "nursing": "ROOM & NURSING", "doctor": "PROFESSIONAL FEES",
                  "investigation": "INVESTIGATIONS", "pharmacy": "PHARMACY", "consumable": "CONSUMABLES",
                  "procedure": "PROCEDURES / OT", "misc": "OTHER CHARGES"}
# Payable consumables only: none of these appear on IRDAI's non-payable lists.
CONSUMABLES = [("Syringe 5ml", 8, 20), ("Infusion Set", 60, 150),
               ("Foley Catheter 16Fr", 120, 300), ("Suture Vicryl 2-0", 250, 600)]
# Payable items that LOOK like non-payable ones (hard negatives for matching):
# e.g. "Oxygen Therapy" is payable, but "oxygen mask" is on IRDAI List I.
HARD_PAYABLE = [("Oxygen Therapy Charges", 300, 900), ("Dressing Charges", 200, 600),
                ("Blood Transfusion Charges", 1500, 3500), ("Physiotherapy Session", 500, 1200)]
SUFFIXES = [" (Disposable)", " - 1 Pkt", " x 10", " Pcs", " (Sterile)"]


def bill_style(name: str, rng: random.Random) -> str:
    """Write a name the way real bills do: caps, pack suffixes, typos, abbreviations.

    This stops the evaluation from being too easy: if bills used exactly the names in
    the reference list, matching would trivially score 100%.
    """
    r = rng.random()
    if r < 0.35:
        return name
    if r < 0.55:
        return name.upper()
    if r < 0.75:
        return name + rng.choice(SUFFIXES)
    ws = name.split()
    i = rng.randrange(len(ws))
    w = ws[i]
    if r < 0.88 and len(w) > 4:          # typo: swap two neighbouring letters
        j = rng.randrange(1, len(w) - 2)
        ws[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    elif len(w) > 4:                      # abbreviation: drop vowels after the first letter
        ws[i] = w[0] + "".join(c for c in w[1:] if c.lower() not in "aeiou")
    return " ".join(ws)


PROCEDURES = [("Laparoscopic Appendectomy - Surgeon Fee", 30000, 60000),
              ("Anaesthesia Charges", 8000, 15000), ("OT Charges", 12000, 25000)]


def load_non_payable(path: Path) -> list[dict]:
    with path.open() as f:
        return [{"canonical": r["canonical_item"],
                 "aliases": [a for a in r["aliases"].split("|") if a] or [r["canonical_item"].title()],
                 "category": ItemCategory(r.get("bill_category") or "misc")}
                for r in csv.DictReader(f)]


def money(rng: random.Random, lo: float, hi: float) -> float:
    return float(round(rng.uniform(lo, hi) / 10) * 10)


def item(desc, cat, qty, rate, status=PayableStatus.PAYABLE, ref=None) -> LineItem:
    return LineItem(description=desc, category=cat, quantity=qty, rate=rate,
                    amount=round(qty * rate, 2), payable_status=status, reference_item=ref)


def make_bill(i: int, rng: random.Random, fake: Faker, non_payable: list[dict]) -> Bill:
    admit = date(2026, 1, 1) + timedelta(days=rng.randint(0, 300))
    days = rng.randint(1, 7)
    room_type = rng.choice(list(ROOM_TYPES))
    rent = money(rng, *ROOM_TYPES[room_type])

    # ~25% of stays of 2+ days include 1-3 ICU days, billed as their own line (category icu)
    icu_days = rng.randint(1, min(3, days - 1)) if days >= 2 and rng.random() < 0.25 else 0
    items = [item(f"Room Rent - {room_type}", ItemCategory.ROOM, days - icu_days, rent,
                  PayableStatus.SUBJECT_TO_LIMIT),
             # ICU charges already include critical care nursing (policy def. 3.29): ward days only
             item("Nursing Charges", ItemCategory.NURSING, days - icu_days, money(rng, 500, 1500))]
    if icu_days:
        items.insert(1, item(rng.choice(ICU_NAMES), ItemCategory.ICU, icu_days, money(rng, *ICU_RATE),
                             PayableStatus.SUBJECT_TO_LIMIT))
    items.append(item(f"Consultant Visit - Dr. {fake.last_name()}", ItemCategory.DOCTOR,
                      rng.randint(days, days * 2), money(rng, 800, 2000)))
    for name, lo, hi in rng.sample(INVESTIGATIONS, rng.randint(2, 5)):
        items.append(item(name, ItemCategory.INVESTIGATION, 1, money(rng, lo, hi)))
    short_names = rng.random() < 0.5
    daywise = rng.random() < 0.5  # some hospitals print one pharmacy line per day
    for name, lo, hi in rng.sample(PHARMACY, rng.randint(3, 6) if daywise else rng.randint(2, 5)):
        label = PHARMACY_SHORT[name] if short_names else name
        rate = money(rng, lo, hi)
        for _ in range(days if daywise else 1):
            items.append(item(label, ItemCategory.PHARMACY, rng.randint(1, 4) if daywise
                              else rng.randint(2, 10), rate))
    for name, lo, hi in rng.sample(CONSUMABLES, rng.randint(1, 3)):
        items.append(item(name, ItemCategory.CONSUMABLE, rng.randint(1, 6), money(rng, lo, hi)))
    for name, lo, hi in rng.sample(HARD_PAYABLE, rng.randint(0, 2)):
        items.append(item(name, ItemCategory.PROCEDURE, 1, money(rng, lo, hi)))
    if rng.random() < 0.4:
        for name, lo, hi in PROCEDURES:
            items.append(item(name, ItemCategory.PROCEDURE, 1, money(rng, lo, hi)))
    for np_item in rng.sample(non_payable, rng.randint(2, 5)):
        # Answer key follows the policy: a List I item covered by a specific clause (road
        # ambulance) is "subject to limit", not "non-payable". Same random draws as before.
        status = (PayableStatus.SUBJECT_TO_LIMIT if np_item["canonical"] in LIMITED_COVER
                  else PayableStatus.NON_PAYABLE)
        items.append(item(bill_style(rng.choice(np_item["aliases"]), rng), np_item["category"], rng.randint(1, 4),
                          money(rng, 30, 400), status, np_item["canonical"]))
    head = 4 if icu_days else 3  # keep room/(ICU)/nursing/doctor first, shuffle the rest like real bills
    rest = items[head:]
    rng.shuffle(rest)
    items = items[:head] + rest

    gross = round(sum(x.amount for x in items), 2)
    discount = round(gross * rng.choice([0, 0, 0.02, 0.05]), 2)
    return Bill(bill_number=f"IPD/{admit.year}/{i:05d}",
                hospital_name=f"{fake.last_name()} Multispeciality Hospital (fictional)",
                patient_name=fake.name(), admission_date=admit,
                discharge_date=admit + timedelta(days=days), room_type=room_type,
                room_rent_per_day=rent, line_items=items, gross_total=gross,
                discount=discount, net_payable=round(gross - discount, 2))


def write_pdf(bill: Bill, path: Path, layout: str = "simple", rng: random.Random | None = None,
              fake: Faker | None = None) -> None:
    """Render a bill. Layouts differ the way real hospital bills do:
      simple    - one table, S.No / Description / Qty / Rate / Amount
      sectioned - items grouped under headings (PHARMACY, ...) with a Sub Total per section
      dated     - extra Date and Code columns; long bills run over several pages
    """
    rng = rng or random.Random(0)
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, topMargin=36, bottomMargin=36)
    uhid = f"UHID{rng.randint(100000, 999999)}"
    phone = f"9{rng.randint(100000000, 999999999)}"
    head = [Paragraph(f"<b>{bill.hospital_name}</b>", styles["Title"]),
            Paragraph(f"Final Bill No: {bill.bill_number} &nbsp;&nbsp; {uhid}", styles["Normal"]),
            Paragraph(f"Patient Name: {bill.patient_name} &nbsp;&nbsp; Mobile: {phone}", styles["Normal"]),
            Paragraph(f"Admission: {bill.admission_date:%d-%m-%Y} &nbsp;&nbsp; Discharge: {bill.discharge_date:%d-%m-%Y}"
                      f" &nbsp;&nbsp; Room: {bill.room_type}", styles["Normal"]),
            Spacer(1, 10)]
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
             ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
             ("FONTSIZE", (0, 0), (-1, -1), 8.5)]

    if layout == "dated":
        rows = [["Date", "Code", "Description", "Qty", "Rate", "Amount"]]
        day = 0
        for li in bill.line_items:
            if li.category == ItemCategory.PHARMACY:
                day = min(day + 1, max(bill.length_of_stay - 1, 0))
            d = bill.admission_date + timedelta(days=day if li.category == ItemCategory.PHARMACY
                                                else rng.randint(0, max(bill.length_of_stay - 1, 0)))
            rows.append([f"{d:%d/%m/%y}", f"{li.category.value[:3].upper()}{rng.randint(100, 999)}",
                         li.description, f"{li.quantity:g}", f"{li.rate:,.2f}", f"{li.amount:,.2f}"])
        widths, amount_col = [52, 50, 220, 35, 70, 75], 5
    else:
        rows = [["S.No", "Description", "Qty", "Rate (Rs.)", "Amount (Rs.)"]]
        if layout == "sectioned":
            order = list(dict.fromkeys(SECTION_TITLES[li.category.value] for li in bill.line_items))
            n = 0
            for title in order:
                rows.append(["", title, "", "", ""])
                style.append(("FONTNAME", (1, len(rows) - 1), (1, len(rows) - 1), "Helvetica-Bold"))
                sub = 0.0
                for li in bill.line_items:
                    if SECTION_TITLES[li.category.value] == title:
                        n += 1
                        sub += li.amount
                        rows.append([n, li.description, f"{li.quantity:g}", f"{li.rate:,.2f}", f"{li.amount:,.2f}"])
                rows.append(["", "Sub Total", "", "", f"{sub:,.2f}"])
        else:
            for n, li in enumerate(bill.line_items, 1):
                rows.append([n, li.description, f"{li.quantity:g}", f"{li.rate:,.2f}", f"{li.amount:,.2f}"])
        widths, amount_col = [35, 260, 40, 80, 90], 4
    pad = [""] * (len(widths) - 3)  # empty cells between the label and the amount column
    rows += [["", "Gross Total", *pad, f"{bill.gross_total:,.2f}"],
             ["", "Less: Discount", *pad, f"{bill.discount:,.2f}"],
             ["", "Net Payable", *pad, f"{bill.net_payable:,.2f}"]]
    style.append(("ALIGN", (amount_col - 2, 0), (-1, -1), "RIGHT"))
    table = Table(rows, colWidths=widths, repeatRows=1)  # header repeats on every page
    table.setStyle(TableStyle(style))
    doc.build(head + [table])


def make_scanned(pdf_path: Path, rng: random.Random) -> None:
    """Turn a digital PDF into an image-only 'scan': slight rotation, blur, noise, JPEG
    artefacts. The text layer is gone, so the pipeline has to use OCR."""
    import io

    import numpy as np
    import pymupdf
    from PIL import Image, ImageFilter

    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=150)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
            img = img.rotate(rng.uniform(-1.5, 1.5), expand=True, fillcolor=255)
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
            arr = np.asarray(img, dtype=np.int16)
            noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 8, arr.shape)
            img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=rng.randint(45, 75))
            pages.append(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    pages[0].save(pdf_path, "PDF", save_all=True, append_images=pages[1:], resolution=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "synthetic")
    ap.add_argument("--scanned", type=float, default=0.3, help="share of bills saved as noisy scans")
    args = ap.parse_args()

    rng, fake = random.Random(args.seed), Faker("en_IN")
    Faker.seed(args.seed)
    non_payable = load_non_payable(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")
    args.out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    for i in range(1, args.n + 1):
        bill = make_bill(i, rng, fake, non_payable)
        layout = rng.choice(LAYOUTS)
        scanned = rng.random() < args.scanned
        pdf = args.out / f"bill_{i:04d}.pdf"
        write_pdf(bill, pdf, layout, rng, fake)
        if scanned:
            make_scanned(pdf, rng)
        data = bill.model_dump(mode="json")
        # Sum insured for the payout evaluation; its own RNG so it never changes the bills
        si = random.Random(args.seed * 100003 + i).choice(SUM_INSURED_CHOICES)
        data["_meta"] = {"layout": layout, "scanned": scanned, "sum_insured": si}  # ignored by Bill
        (args.out / f"bill_{i:04d}.json").write_text(json.dumps(data, indent=2))
        counts[layout] += 1
        counts["scanned"] += scanned
    print(f"Wrote {args.n} bills to {args.out}: {dict(counts)}")


if __name__ == "__main__":
    main()
