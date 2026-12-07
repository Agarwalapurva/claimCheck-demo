"""Static Space page: built from the saved pipeline results, safe to embed, nothing private."""
import json
import re

from claimcheck.demo import SAMPLES
from scripts import build_space


def test_static_page_embeds_every_sample_result_unchanged():
    html = build_space.static_page()
    assert "__DATA__" not in html and "__GITHUB" not in html
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1))
    assert [d["title"] for d in data] == list(SAMPLES)
    for d in data:
        saved = json.loads((build_space.ROOT / "demo" / "results" / (d["pdf"][:-4] + ".json")).read_text(encoding="utf-8"))
        assert d["report"] == saved["report"]                       # shown exactly as the pipeline produced it
        assert d["report"]["disclaimer"].startswith("Estimate only")


def test_script_end_tag_in_data_cannot_break_out_of_the_page():
    assert build_space.static_page().count("</script>") == 2        # data block + the page script only


def test_static_bundle_has_only_page_card_and_sample_pdfs(monkeypatch, tmp_path):
    monkeypatch.setattr(build_space, "OUT", tmp_path / "space")
    out = build_space.build("static")
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == ["README.md", "index.html"] + sorted(f"samples/{pdf}" for pdf, _ in SAMPLES.values())
    assert "sdk: static" in (out / "README.md").read_text(encoding="utf-8")
