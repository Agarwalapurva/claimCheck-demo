"""Image clean-up tests on synthetic pictures (no OCR, no files needed)."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from claimcheck.ocr_clean import ALL_STEPS, clean, deskew, otsu_level, skew_angle, threshold, upscale


def text_rows(width=1200, height=900) -> Image.Image:
    """White page with dark horizontal bars, like rows of a bill table."""
    img = Image.new("L", (width, height), 255)
    d = ImageDraw.Draw(img)
    for y in range(80, height - 80, 45):
        d.rectangle([100, y, width - 100, y + 14], fill=20)
    return img


@pytest.mark.parametrize("tilt", [-2.0, -0.8, 1.3])
def test_skew_angle_finds_the_tilt(tilt):
    tilted = text_rows().rotate(tilt, expand=True, fillcolor=255)
    assert skew_angle(tilted) == pytest.approx(-tilt, abs=0.15)  # rotate back by -tilt


def test_deskew_straightens_big_tilts():
    tilted = text_rows().rotate(3.5, expand=True, fillcolor=255)
    assert abs(skew_angle(deskew(tilted))) <= 0.1


@pytest.mark.parametrize("tilt", [0.0, 1.5])
def test_small_tilts_are_left_to_tesseract(tilt):
    page = text_rows().rotate(tilt, expand=True, fillcolor=255) if tilt else text_rows()
    assert deskew(page) is page


def test_otsu_splits_ink_from_paper():
    gray = np.array([30] * 500 + [220] * 500, dtype=np.uint8).reshape(10, 100)
    assert 30 <= otsu_level(gray) < 220
    out = np.asarray(threshold(Image.fromarray(gray)))
    assert set(np.unique(out)) == {0, 255}            # pure black and white only


def test_upscale_only_enlarges_small_images():
    assert upscale(Image.new("L", (1240, 1754))).width == 2480
    big = Image.new("L", (3000, 4000))
    assert upscale(big) is big


def test_clean_runs_steps_in_fixed_order_and_rejects_unknown():
    out = clean(text_rows().convert("RGB"), tuple(reversed(ALL_STEPS)))  # order given doesn't matter
    assert out.mode == "L" and set(np.unique(np.asarray(out))) <= {0, 255}
    with pytest.raises(ValueError, match="unknown"):
        clean(text_rows(), ("sharpen",))


def test_cleanup_never_adds_ink():
    """Clean-up may straighten or crisp the picture, but must not create text: a blank page
    stays blank (no invented characters)."""
    blank = Image.new("RGB", (1240, 1754), "white")
    out = np.asarray(clean(blank))
    assert (out == 255).all()
