# Reference data sources

## irdai_non_payable_items.csv
IRDAI, *Modification Guidelines on Standardization in Health Insurance*, circular dated
27 September 2019, Annexure I (the same lists appear as Annexure A in Arogya Sanjeevani wordings).

| List | Meaning | Items |
|---|---|---|
| I | Not covered (optional cover may be offered by some policies; not in Arogya Sanjeevani) | 68 |
| II | Included in room charges; hospitals should not bill separately | 37 |
| III | Included in procedure charges | 23 |
| IV | Included in cost of treatment | 18 |

- Copy of the circular used: https://www.paramounttpa.com/Home/Download/Modification_Guidelines_on_Standardzation.pdf
- Official source: irdai.gov.in (circulars section) — download and keep a copy in `data/private/`.

`canonical_item` follows the circular's wording (lower-cased). `aliases` and `bill_category`
are ours: common ways the item appears on hospital bills, used for matching and synthetic bills.

## arogya_sanjeevani_limits.yaml
See the `sources` block inside the file (policy wording clause numbers included).

## Re-check against the 2024-25 wording (2026-11-28)

| Source | Reference | Used for |
|---|---|---|
| New India Assurance, *Arogya Sanjeevani Policy* wording | UIN NIAHLIP25044V022425 (2024-25 version) — https://www.newindia.co.in/assets/docs/know-more/health/arogya-sanjeevani/POLICY%20CLAUSES%20Arogya%20Sanjeevani.pdf | Room/ICU limits (cl. 4.1 a-b), proportionate deduction (cl. 4.1 Note b), cataract (4.3), pre/post (4.4-4.5), modern treatments (4.6), ambulance (4.1.1 e), co-pay (9.5), Annexure A Lists I-IV |
| IRDAI, *Master Circular on Health Insurance Business* | Ref IRDAI/HLT/CIR/PRO/84/5/2024, dated 29.05.2024 — https://irdai.gov.in/document-detail?documentId=4942918 | Checked for proportionate-deduction rules: none in the circular text (it supersedes older circulars listed in its Annexure-6, not yet read) |

Results:
- **Annexure A Lists I-IV:** identical to `irdai_non_payable_items.csv` (68/37/23/18 items,
  compared item by item; only spacing differs, e.g. "COLDPACK" vs "cold pack").
- **Limits:** room 2% / Rs 5,000, ICU 5% / Rs 10,000, co-pay 5%, AYUSH 100%, modern
  treatments 50%, pre 30 / post 60 days — unchanged.
- **Proportionate deduction:** exempts only "cost of medicines". Claims that IRDAI also exempts
  ICU, diagnostics, implants and devices come from secondary sites (Ditto, RTI wiki) and were
  not found in the primary documents above; they are shown as report caveats, not applied.
  One other insurer (Generali Central) applies the ratio to implants, devices and diagnostics.
- **New details:** cataract limit is per eye per policy year; road ambulance capped at Rs 2,000
  per hospitalisation (but List I also lists "AMBULANCE": conflict, not applied yet); payout cap
  is sum insured plus cumulative bonus (not modelled yet).
