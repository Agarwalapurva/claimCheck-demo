"""Image clean-up before OCR. Changes only the picture, never the text or numbers.

A scan or phone photo is tilted, grainy and grey. Tesseract reads straight, crisp,
black-on-white text best, so each step removes one kind of mess:

  grayscale  colour carries no information for text
  upscale    Tesseract works best around 300 dpi (A4 page about 2,480 px wide)
  denoise    a median filter removes speckles that OCR would read as dots or commas
  deskew     find the tilt angle and straighten the page, so each table row stays one line
  threshold  Otsu's method picks the grey level that best separates ink from paper

Which steps are on by default is decided by measurement (scripts/evaluate_ocr.py),
tuned on dev scans and reported on held-out scans.
"""
import numpy as np
from PIL import Image, ImageFilter

ALL_STEPS = ("grayscale", "upscale", "denoise", "deskew", "threshold")
# Tesseract copes with small tilts itself; rotating re-draws every pixel and on dev scans
# (tilt <= 1.5 deg) cost about 6 table rows over 6 bills. So only straighten bigger tilts
# (phone photos), where it matters a lot (see eval/results/ocr_*.json).
DESKEW_MIN_ANGLE = 2.0
A4_WIDTH_300DPI = 2480


def grayscale(img: Image.Image) -> Image.Image:
    return img.convert("L")


def upscale(img: Image.Image, min_width: int = A4_WIDTH_300DPI) -> Image.Image:
    if img.width >= min_width:
        return img
    factor = min_width / img.width
    return img.resize((round(img.width * factor), round(img.height * factor)), Image.LANCZOS)


def denoise(img: Image.Image) -> Image.Image:
    return img.filter(ImageFilter.MedianFilter(3))


def otsu_level(gray: np.ndarray) -> int:
    """Grey level that maximises the between-class variance of ink vs paper (Otsu, 1979)."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    levels = np.arange(256)
    w0 = np.cumsum(hist)                 # pixels at or below each level
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * levels)
    mean0 = np.divide(m0, w0, out=np.zeros(256), where=w0 > 0)
    mean1 = np.divide(m0[-1] - m0, w1, out=np.zeros(256), where=w1 > 0)
    return int(np.argmax(w0 * w1 * (mean0 - mean1) ** 2))


def threshold(img: Image.Image) -> Image.Image:
    gray = np.asarray(img.convert("L"))
    level = otsu_level(gray)
    return Image.fromarray(np.where(gray > level, 255, 0).astype(np.uint8))


def skew_angle(img: Image.Image, max_angle: float = 5.0) -> float:
    """Angle (degrees, PIL's counter-clockwise convention) that makes text rows horizontal.
    Straight rows give a 'spiky' row-sum profile (ink rows vs blank gaps), so we pick the
    rotation whose row sums vary the most. Coarse search, then fine search around the best."""
    small = img.convert("L")
    small = small.resize((1000, round(1000 * small.height / small.width)))
    ink = np.asarray(small) < otsu_level(np.asarray(small))
    ink_img = Image.fromarray(ink.astype(np.uint8) * 255)

    def score(angle: float) -> float:
        rotated = np.asarray(ink_img.rotate(angle, resample=Image.NEAREST, fillcolor=0))
        return float(np.var(rotated.sum(axis=1)))

    best = max(np.arange(-max_angle, max_angle + 1e-9, 0.5), key=score)
    return round(float(max(np.arange(best - 0.5, best + 0.5 + 1e-9, 0.05), key=score)), 2)


def deskew(img: Image.Image, min_angle: float = DESKEW_MIN_ANGLE) -> Image.Image:
    angle = skew_angle(img)
    if abs(angle) < min_angle:
        return img
    fill = 255 if img.mode == "L" else (255, 255, 255)
    return img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=fill)


STEP_FUNCS = {"grayscale": grayscale, "upscale": upscale, "denoise": denoise,
              "deskew": deskew, "threshold": threshold}


def clean(img: Image.Image, steps: tuple[str, ...] = ALL_STEPS) -> Image.Image:
    """Apply the chosen steps, always in the fixed order of ALL_STEPS (threshold last)."""
    unknown = set(steps) - set(ALL_STEPS)
    if unknown:
        raise ValueError(f"unknown clean-up steps: {sorted(unknown)}")
    for name in ALL_STEPS:
        if name in steps:
            img = STEP_FUNCS[name](img)
    return img
