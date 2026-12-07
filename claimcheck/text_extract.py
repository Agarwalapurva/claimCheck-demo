"""Step 1 of the pipeline: get plain text out of a bill.

Two cases:
  * A "digital" PDF (made by a computer) already contains text -> read it with PyMuPDF.
  * A scanned PDF or a phone photo is just an image -> run Tesseract OCR on it.
We try the cheap, exact method first and fall back to OCR only for pages with no text.
"""
from dataclasses import dataclass
from pathlib import Path

import pymupdf

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MIN_CHARS_PER_PAGE = 20  # fewer than this means the page is probably an image


@dataclass
class ExtractedText:
    text: str
    pages: int
    ocr_pages: int  # how many pages needed OCR (useful for monitoring later)


WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

# Page segmentation mode 6 = "one uniform block of text": Tesseract reads each table row
# left to right. The default (3) splits a bill table into columns, so the description,
# quantity, rate and amount of one item end up far apart and the LLM must re-pair them.
OCR_CONFIG = "--psm 6"

# Image clean-up steps before OCR (see claimcheck/ocr_clean.py). Chosen by
# scripts/evaluate_ocr.py on dev scans; () = off.
OCR_CLEAN_STEPS: tuple[str, ...] = ("grayscale", "denoise")  # dev: rows 0.956 -> 0.963, faster


def find_tesseract() -> str | None:
    """TESSERACT_CMD in .env, else on PATH, else the default Windows install folder."""
    import os
    import shutil

    cmd = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
    if not cmd and WINDOWS_TESSERACT.exists():
        cmd = str(WINDOWS_TESSERACT)
    return cmd


def _ocr_image(image, clean_steps: tuple[str, ...] | None = None) -> str:
    import pytesseract  # imported here so digital PDFs work even without Tesseract installed

    from claimcheck.ocr_clean import clean
    steps = OCR_CLEAN_STEPS if clean_steps is None else clean_steps
    if steps:
        image = clean(image, steps)  # tidy the picture only; the text is still read by OCR

    cmd = find_tesseract()
    if not cmd:
        raise RuntimeError("This bill is a scan/photo and needs Tesseract OCR. Install it "
                           "(Windows: UB Mannheim installer) or set TESSERACT_CMD in .env.")
    pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract.image_to_string(image, config=OCR_CONFIG)


def render_page(page: "pymupdf.Page"):
    from PIL import Image
    pix = page.get_pixmap(dpi=300)  # render the page as a 300-dpi image
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def extract_text(path: str | Path, clean_steps: tuple[str, ...] | None = None) -> ExtractedText:
    """clean_steps: image clean-up before OCR (None = OCR_CLEAN_STEPS default, () = none)."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in IMAGE_SUFFIXES:
        from PIL import Image
        return ExtractedText(text=_ocr_image(Image.open(path), clean_steps), pages=1, ocr_pages=1)

    if suffix != ".pdf":
        raise ValueError(f"Unsupported file type: {suffix}")

    texts, ocr_pages = [], 0
    with pymupdf.open(path) as doc:
        for page in doc:
            text = page.get_text("text")
            if len(text.strip()) < MIN_CHARS_PER_PAGE:
                text = _ocr_image(render_page(page), clean_steps)
                ocr_pages += 1
            texts.append(text)
        pages = len(doc)
    return ExtractedText(text="\n".join(texts), pages=pages, ocr_pages=ocr_pages)
